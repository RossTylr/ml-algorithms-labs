"""shared.methods.communities — community detection from scratch (module 13, Graph & Network, 02 Community Detection,
13.02.01): Newman's modularity of a grouping, Louvain's greedy modularity climb (Blondel, Guillaume, Lambiotte and
Lefebvre 2008), asynchronous label propagation (Raghavan, Albert and Kumara 2007), edge betweenness by Brandes'
accumulation (Brandes 2001), Girvan and Newman's divisive method (Girvan and Newman 2002; Newman and Girvan 2004), and the
degree-preserving rewiring that gives modularity its null (Maslov and Sneppen 2002).

Conventions. A graph is an undirected n × n table A (a NumPy array or a SciPy sparse matrix) with A[i, j] = A[j, i] ≥ 0
the weight of the link between units i and j; a referral network enters as A + Aᵀ. A unit's degree k_i is its row sum
and 2m = Σ_ij A_ij is twice the total link weight. A grouping ("partition") is one label per unit; any labels will do,
and every function returns labels renumbered 0, 1, 2, … in order of first appearance. Louvain and label propagation
visit the units in a random order drawn from `seed`, so their answer can change with the seed; Girvan–Newman breaks
ties between equal betweenness values by taking the first edge in row-major order (i < j). Shortest paths and edge
betweenness count links, not weights: they are for unweighted graphs, and any positive weight counts as one link.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

__all__ = ["modularity", "louvain", "label_propagation", "edge_betweenness", "girvan_newman", "rewire"]

SEED = 42
TIE = 1e-9    # relative tolerance under which two betweenness values or two gains count as equal


def _csr(A, binary: bool = False) -> sparse.csr_array:
    """A as a symmetric, non-negative CSR matrix (binary: every positive weight set to 1)."""
    G = sparse.csr_array(A, dtype=float)
    if G.ndim != 2 or G.shape[0] != G.shape[1]:
        raise ValueError("A must be a square n × n table")
    if G.nnz and G.data.min() < 0:
        raise ValueError("link weights must be non-negative")
    if abs(G - G.T).sum() > 1e-9 * max(1.0, abs(G).sum()):
        raise ValueError("A must be symmetric: pass A + A.T for a referral (directed) network")
    G.eliminate_zeros()
    if binary:
        G.data[:] = 1.0
    return G


def _renumber(labels) -> np.ndarray:
    """Labels renumbered 0, 1, 2, … in order of first appearance."""
    labels = np.asarray(labels)
    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    rank = np.empty(len(first), int)
    rank[np.argsort(first)] = np.arange(len(first))
    return rank[inverse.ravel()]


def modularity(A, labels, resolution: float = 1.0) -> float:
    """Newman's modularity Q of a grouping: the share of link weight inside groups minus the share expected if the
    same units, with the same degrees, were linked at random.

    🗣️ Plain: count the links that stay inside the groups, as a share of all links. Then ask what that share would be
    if every unit kept its number of links but whom it linked to were shuffled at random: busy units would still land
    in the same group by chance now and then. Modularity is the first share minus the second. It is 0 for one group
    holding everyone, negative when groups split more links than chance would, and up to just under 1 when nearly all
    links stay inside many groups of similar size. *Resolution* above 1 raises the chance share, so smaller groups
    score better; below 1, larger groups do.
    💻 Developer: k = A.sum(1); 2m = k.sum(); for each group c: inside_c = Σ A_ij over i, j both in c (each link twice,
    as A is symmetric), tot_c = Σ k_i over i in c; Q = Σ_c inside_c/2m − resolution·(tot_c/2m)². O(n + nnz) time with
    a sparse A, O(n + groups) memory beyond A.
    🔬 Technical: Q = (1/2m) Σ_ij [A_ij − γ k_i k_j / 2m] δ(c_i, c_j) (Newman and Girvan 2004; γ from Reichardt and
    Bornholdt 2006), the configuration model's expected weight k_i k_j / 2m as the null. With γ = 1, Q ∈ [−½, 1) and
    the single group scores 0. A self-loop A_ii counts once in k_i and in inside_c: an aggregated graph whose diagonal
    holds twice the weight inside each node keeps Q equal to Q of the grouping it stands for. Maximising Q is NP-hard
    (Brandes et al. 2008), and the maximum cannot resolve groups with fewer than about √(2m) link ends inside them
    (Fortunato and Barthélemy 2007).

    Hand-derived: two triangles {0, 1, 2} and {3, 4, 5} joined by the link 2–3: m = 7, each triangle has 3 links
    inside and degree total 7, so Q = 2·(3/7 − (7/14)²) = 6/7 − 1/2 = 0.357143; everyone in one group, Q = 1 − 1 = 0;
    every unit alone, Q = −(4·2² + 2·3²)/14² = −34/196 = −0.173469; the triangles at resolution 2, 6/7 − 1 = −0.142857.
    """
    G = _csr(A)
    lab = _renumber(labels)
    if lab.shape != (G.shape[0],):
        raise ValueError("labels must give one group per unit")
    two_m = G.sum()
    if two_m <= 0:
        raise ValueError("A has no links: modularity is undefined")
    C = G.tocoo()
    same = lab[C.row] == lab[C.col]
    K = lab.max() + 1
    inside = np.bincount(lab[C.row[same]], C.data[same], minlength=K)
    tot = np.bincount(lab, np.asarray(G.sum(1)).ravel(), minlength=K)
    return float((inside / two_m - resolution * (tot / two_m) ** 2).sum())


def _local_moves(H, resolution: float, rng, two_m: float, init=None):
    """Louvain's first phase on graph H: move units one at a time to the neighbouring group with the largest
    modularity gain until a full pass moves none, starting from singletons or from the groups `init`.
    Returns (groups, passes, moved anything)."""
    n = H.shape[0]
    ptr, idx, w = H.indptr.tolist(), H.indices.tolist(), H.data.tolist()
    k = np.asarray(H.sum(1)).ravel()
    comm = list(range(n)) if init is None else [int(c) for c in init]
    tot, k = np.bincount(comm, k, minlength=n).tolist(), k.tolist()
    order = rng.permutation(n).tolist()
    passes, moved = 0, False
    while True:
        passes += 1
        changed = 0
        for i in order:
            ci, links = comm[i], {}
            for p in range(ptr[i], ptr[i + 1]):
                j = idx[p]
                if j != i:
                    links[comm[j]] = links.get(comm[j], 0.0) + w[p]
            tot[ci] -= k[i]
            ki = resolution * k[i] / two_m
            best, gain = ci, links.get(ci, 0.0) - ki * tot[ci]
            for c, kin in links.items():
                g = kin - ki * tot[c]
                if g > gain + TIE * max(1.0, abs(gain)):
                    best, gain = c, g
            tot[best] += k[i]
            if best != ci:
                comm[i] = best
                changed += 1
        if changed == 0:
            break
        moved = True
    return _renumber(comm), passes, moved


def louvain(A, resolution: float = 1.0, seed: int = SEED, start=None, max_levels: int = 50) -> dict:
    """Louvain: climb modularity greedily, one unit at a time, then merge each group into a single node and climb
    again, until no node moves.

    🗣️ Plain: start with every unit in a group of its own. Take the units one at a time, in a shuffled order, and move
    each into the neighbouring group that raises modularity the most; leave it where it is if no move raises it. Go
    round again until nobody moves. Then treat each group as one big unit, its links to other groups added up, and
    repeat the whole thing on the smaller network, until even the big units stop moving. Once units are merged they
    move together, so a unit put in the wrong group early cannot leave it on its own later. A different shuffle can
    end in a different grouping: it finds a good grouping, not necessarily the best.
    💻 Developer: member = range(n) (or the groups in `start`); repeat: comm, passes, moved = local_moves(H) (visit
    nodes in rng.permutation order; gain(c) = k_i,in(c) − γ k_i tot_c / 2m, with i taken out of its own group first;
    move to the best group only if it beats staying by more than a relative 1e-9; repeat passes until none moves); if
    nothing moved: stop (with `start`, the first level is kept even if nothing moved); member = comm[member];
    H = PᵀHP with P the node-to-group indicator. Returns {"labels", "q" (modularity of "labels"), "levels" (labels
    after each level), "modularity" (per level), "passes" (per level)}. A pass costs O(nnz); the levels shrink the graph
    quickly, so a run is close to O(nnz) in practice. Memory O(n + nnz).
    🔬 Technical: Blondel et al. (2008). Moving isolated node i into group c changes Q by (1/m)[k_i,in(c) − γ k_i
    Σ_tot(c)/2m]; each accepted move raises Q strictly, and Q is bounded, so every phase ends, and the run ends when a
    level moves no node. Each level ends at a local optimum for moving one of that level's nodes; the final grouping
    need not be one for moving a single unit of the original graph, nor the maximum of Q (NP-hard), and it depends on
    the visiting order. Groups can come out internally disconnected (Traag, Waltman and van Eck 2019). Started from a
    grouping (`start`), the first level climbs from it instead of from singletons.

    Hand-derived: two triangles {0, 1, 2} and {3, 4, 5} joined by 2–3 (m = 7) → the triangles, Q = 0.357143, for any
    seed. From singletons, unit 0's gain for joining unit 1 is k_in − γk_0·tot/2m = 1 − 2·2/14 = 0.714286 (ΔQ =
    0.714286/7 = 0.102041) against 0 for staying alone. Two triangles with no link between them → two groups, Q = 0.5.
    Started from {0, 1, 2, 3} and {4, 5} (Q = 0.122449), unit 3 moves (gain 2 − 3·4/14 = 1.142857 against 1 − 3·7/14 =
    −0.5 for staying) and the triangles result, Q = 0.357143. Started from everyone in one group, nothing moves (a unit
    only joins a neighbour's group, and Louvain never splits one), so Q stays 0.
    """
    G = _csr(A)
    n, two_m = G.shape[0], G.sum()
    if two_m <= 0:
        raise ValueError("A has no links")
    if start is not None and np.shape(start) != (n,):
        raise ValueError("start must give one group per unit")
    rng = np.random.RandomState(seed)
    member, H = np.arange(n), G
    levels, qs, passes = [], [], []
    while len(levels) < max_levels:
        init = _renumber(start) if (start is not None and not levels) else None
        comm, p, moved = _local_moves(H, resolution, rng, two_m, init)
        if not moved and init is None:
            break
        member = comm[member]
        levels.append(_renumber(member))
        qs.append(modularity(G, member, resolution))
        passes.append(p)
        P = sparse.csr_array((np.ones(len(comm)), (np.arange(len(comm)), comm)), shape=(len(comm), comm.max() + 1))
        H = sparse.csr_array(P.T @ H @ P)
    labels = _renumber(member)
    return {"labels": labels, "q": modularity(G, labels, resolution), "levels": levels, "modularity": qs,
            "passes": passes}


def label_propagation(A, seed: int = SEED, max_sweeps: int = 100, history: bool = False) -> dict:
    """Asynchronous label propagation: every unit takes the label most common among its neighbours, until every unit
    already holds one of its neighbours' most common labels.

    🗣️ Plain: give every unit a name tag of its own. Then, in a shuffled order, each unit looks at its neighbours'
    tags and takes the tag most of them carry (a tie is settled by a coin toss; a unit keeps its own tag if that is
    one of the most common). Go round again, in a new shuffled order, until a whole round changes nothing. Tags spread
    through tightly linked groups and are meant to stop at the thin links between them. No score is computed, and
    the answer depends on the shuffles: two runs can give different groupings.
    💻 Developer: labels = range(n); repeat (at most max_sweeps): for i in rng.permutation(n): tally the link weight
    to each neighbour label; best = labels with the top tally (within a relative 1e-9); if labels[i] not in best:
    labels[i] = sorted(best)[rng.randint(len(best))]; until a sweep changes nothing. Returns {"labels", "sweeps",
    "changes" (units relabelled per sweep), "converged"}, and with history=True "history": a (sweeps + 1) × n table of
    the raw labels, row 0 the start, where a raw label is the index of the unit whose tag it was. A sweep is O(nnz);
    memory O(n) (O(sweeps·n) with history).
    🔬 Technical: Raghavan, Albert and Kumara (2007), asynchronous updates with uniform random tie-breaking. The stop
    rule is their condition: each unit's label is among the labels of maximal weight in its neighbourhood. No
    objective is optimised (Tibély and Kertész 2008 relate the stable states to the local minima of a Potts model's
    energy); on a connected graph one label covering every unit also meets the stop rule. The number of sweeps is
    not bounded in general, so `converged` reports whether the rule was met within max_sweeps. Isolated units keep
    their own label.

    Hand-derived: two triangles with no link between them → two groups after 2 sweeps, the first relabelling 4 units
    (two per triangle: the first unit visited takes a neighbour's tag, and of the other two exactly one must change),
    the second none, for any seed. The path 0–1 → one group: whichever unit is visited first takes the other's tag,
    so the sweeps change 1 then 0 units.
    """
    G = _csr(A)
    n = G.shape[0]
    ptr, idx, w = G.indptr.tolist(), G.indices.tolist(), G.data.tolist()
    rng = np.random.RandomState(seed)
    labels, changes, trail = list(range(n)), [], [list(range(n))]
    for _ in range(max_sweeps):
        changed = 0
        for i in rng.permutation(n).tolist():
            tally = {}
            for p in range(ptr[i], ptr[i + 1]):
                j = idx[p]
                if j != i:
                    tally[labels[j]] = tally.get(labels[j], 0.0) + w[p]
            if not tally:
                continue
            top = max(tally.values())
            best = sorted(lab for lab, t in tally.items() if t >= top - TIE * top)
            if labels[i] not in best:
                labels[i] = best[rng.randint(len(best))]
                changed += 1
        changes.append(changed)
        if history:
            trail.append(list(labels))
        if changed == 0:
            break
    out = {"labels": _renumber(labels), "sweeps": len(changes), "changes": np.array(changes),
           "converged": bool(changes[-1] == 0)}
    if history:
        out["history"] = np.array(trail)
    return out


def _brandes(G: sparse.csr_array) -> np.ndarray:
    """Edge betweenness on an unweighted symmetric CSR graph, every source at once. Tables are unit × source: column
    s holds the breadth-first search from s (σ: shortest-path counts, dist: levels, δ: dependencies)."""
    n = G.shape[0]
    rows, cols = G.nonzero()
    sigma, dist = np.eye(n), np.where(np.eye(n, dtype=bool), 0, -1)
    front, levels = np.eye(n), [np.eye(n, dtype=bool)]
    while True:
        nxt = G @ front                                   # paths from each source into each unit, one step on
        new = (nxt > 0) & (dist < 0)
        if not new.any():
            break
        front = nxt * new
        sigma += front
        dist += new * (len(levels) + 1)                   # −1 (unreached) becomes the level number
        levels.append(new)
    delta = np.zeros((n, n))
    for k in range(len(levels) - 1, 0, -1):               # δ_s(v) = σ_sv Σ_w (1 + δ_s(w))/σ_sw, w one level deeper
        C = np.divide(1.0 + delta, sigma, out=np.zeros((n, n)), where=levels[k])
        delta += (G @ C) * sigma * levels[k - 1]
    C = np.divide(1.0 + delta, sigma, out=np.zeros((n, n)), where=dist > 0)
    step = dist[cols] == dist[rows] + 1                   # source s sees link rows→cols one level apart
    eb = (sigma[rows] * C[cols] * step).sum(1)
    B = np.zeros((n, n))
    B[rows, cols] = eb
    return (B + B.T) / 2.0


def edge_betweenness(A) -> np.ndarray:
    """Edge betweenness: for every link, the number of pairs of units whose shortest paths run along it (a pair with
    several shortest paths shares its one count between them equally).

    🗣️ Plain: for every pair of units, find the shortest chain of links between them. A link that many of these
    chains must cross is a bridge: a link between groups carries every chain from one group to the other, while a
    link inside a group carries only a few. Edge betweenness counts the chains through each link, sharing a pair's
    count equally when it has several shortest chains.
    💻 Developer: Brandes' accumulation, all sources at once: a breadth-first search from every unit gives, level by
    level, σ_st (number of shortest paths) in an n × n table; then, from the deepest level back, δ_s(v) = Σ_w
    σ_sv/σ_sw·(1 + δ_s(w)) over links v–w with w one level further from s, each term added to link v–w. Returns the
    n × n symmetric table B with B[i, j] the betweenness of link i–j (0 where there is no link). O(L·n·nnz) time for L
    BFS levels and O(L·n²) memory (dense tables; Brandes' one-source-at-a-time loop is O(n·m) time and O(n + m)
    memory). Links count as 1 whatever their weight.
    🔬 Technical: c_B(e) = Σ_{s<t} σ_st(e)/σ_st (Anthonisse 1971; Girvan and Newman 2002), computed with Brandes'
    (2001) dependency recursion δ_s(v) = Σ_{w: v ∈ P_s(w)} (σ_sv/σ_sw)(1 + δ_s(w)); summing over every source counts
    each unordered pair twice, so the sum is halved (networkx's edge_betweenness_centrality, normalized=False). Σ_e
    c_B(e) = Σ_{s<t} d(s, t) over connected pairs. Pairs in different components contribute nothing.

    Hand-derived: the path 0–1–2 → B[0, 1] = B[1, 2] = 2. Two triangles {0, 1, 2}, {3, 4, 5} joined by 2–3 → the
    bridge carries 3·3 = 9 pairs; 0–2 and 1–2 carry 1 + 3 = 4; 0–1 carries 1; the total 27 is the sum of the
    distances between the 15 pairs.
    """
    return _brandes(_csr(A, binary=True))


def girvan_newman(A, max_removals: int | None = None, seed: int | None = None) -> dict:
    """Girvan–Newman: remove the link with the highest edge betweenness, recompute betweenness, and repeat; every time
    the network falls into more pieces, record the pieces as a grouping and its modularity; keep the best.

    🗣️ Plain: the links between groups are the bridges that many shortest chains must cross. Cut the busiest bridge,
    recount (other links become bridges once it is gone), cut the next, and so on. The network falls apart into
    pieces, then smaller pieces: a family tree of groupings. To pick one, score each by modularity and keep the
    highest. Each cut needs a full recount, so the method is slow on large networks.
    💻 Developer: edges = links i < j; B = edge_betweenness(A); repeat: cut the alive edge with the largest B (ties,
    within a relative 1e-9: the first in row-major order, or, given `seed`, one drawn by np.random.RandomState(seed));
    recompute B only on the piece(s) that held it (no shortest path crosses between pieces); if the number of pieces
    rose, record labels and Q (on the original A). Stops when no link is left or after max_removals. Returns
    {"labels", "q" (the best recorded), "splits" (dict of arrays: removed, pieces, q, one entry per recorded grouping,
    the first with nothing removed), "partitions" (labels per split), "order" (edges cut, as (i, j)),
    "cut_betweenness", "ties" (edges tied at the top when each was cut), "recomputations", "work" (Σ n_piece·nnz_piece
    over recomputations)}. O(m) recomputations of O(L·n·nnz) each: about O(m²n) on sparse graphs.
    🔬 Technical: Girvan and Newman (2002), with the modularity stopping rule of Newman and Girvan (2004). Unweighted
    shortest paths; the dendrogram is deterministic given the tie rule, and another tie rule can give another
    dendrogram. Q is evaluated on the original graph for each set of connected pieces, so isolated units are groups
    of one. The maximum over the dendrogram need not be the maximum of Q over all groupings.

    Hand-derived: two triangles {0, 1, 2}, {3, 4, 5} joined by 2–3 → the bridge (betweenness 9) is cut first, giving
    the two triangles, Q = 0.357143; the next cut (betweenness 1: all six triangle links tie, 0–1 is taken first)
    leaves the pieces unchanged, and the one after (0–2, betweenness 2, tied with 1–2) cuts unit 0 off. With a random
    tie rule the bridge still goes first (it is not tied) and the best grouping is still the two triangles.
    """
    G = _csr(A, binary=True)
    n = G.shape[0]
    r, c = G.nonzero()
    keep = r < c
    iu, ju = r[keep], c[keep]
    order_ = np.lexsort((ju, iu))
    iu, ju = iu[order_], ju[order_]
    m = len(iu)
    alive, eb = np.ones(m, bool), np.zeros(m)
    B = _brandes(G)
    eb[:] = B[iu, ju]
    pieces, lab = connected_components(G, directed=False)
    best_q = modularity(G, lab) if m else 0.0
    splits = {"removed": [0], "pieces": [pieces], "q": [best_q]}
    partitions, best_lab = [_renumber(lab)], _renumber(lab)
    cut, cut_b, ties = [], [], []
    recomputations, work, removed = 1, n * G.nnz, 0
    limit = m if max_removals is None else min(m, max_removals)
    rng = None if seed is None else np.random.RandomState(seed)
    while removed < limit:
        top = eb[alive].max()
        cand = np.flatnonzero(alive & (eb >= top - TIE * max(1.0, top)))
        e = cand[0] if rng is None or len(cand) == 1 else cand[rng.randint(len(cand))]
        alive[e], removed = False, removed + 1
        cut.append((int(iu[e]), int(ju[e])))
        cut_b.append(float(top))
        ties.append(len(cand))
        H = sparse.csr_array((np.ones(2 * alive.sum()), (np.r_[iu[alive], ju[alive]], np.r_[ju[alive], iu[alive]])),
                             shape=(n, n))
        new_pieces, lab = connected_components(H, directed=False)
        hit = np.flatnonzero(np.isin(lab, [lab[iu[e]], lab[ju[e]]]))
        sub = H[hit][:, hit]
        if sub.nnz:
            pos = np.full(n, -1)
            pos[hit] = np.arange(len(hit))
            inside = alive & (pos[iu] >= 0)
            eb[inside] = _brandes(sparse.csr_array(sub))[pos[iu[inside]], pos[ju[inside]]]
            recomputations, work = recomputations + 1, work + len(hit) * sub.nnz
        if new_pieces > pieces:
            pieces = new_pieces
            q = modularity(G, lab)
            splits["removed"].append(removed)
            splits["pieces"].append(pieces)
            splits["q"].append(q)
            partitions.append(_renumber(lab))
            if q > best_q:
                best_q, best_lab = q, _renumber(lab)
    return {"labels": best_lab, "q": float(best_q), "splits": {k: np.array(v) for k, v in splits.items()},
            "partitions": partitions, "order": cut, "cut_betweenness": np.array(cut_b), "ties": np.array(ties),
            "recomputations": recomputations, "work": int(work)}


def rewire(A, swaps_per_link: float = 10.0, seed: int = SEED) -> np.ndarray:
    """Degree-preserving rewiring: swap the ends of randomly chosen pairs of links, many times, so that every unit keeps
    its number of links but whom it is linked to is shuffled.

    🗣️ Plain: take two links at random, say A–B and C–D, and swap their partners to make A–D and C–B, unless that
    would link a unit to itself or duplicate a link that already exists. Repeat many times. Every unit ends with as
    many links as it started with, but any grouping by site or team is shuffled away. It is the network modularity
    compares against: what links would look like by chance, with the same busy and quiet units.
    💻 Developer: edges = links i < j; repeat swaps_per_link·m times: pick edges e ≠ f at random, (a, b), (c, d) = the
    two edges, each read in a random direction; if a, b, c, d give a self-link or an existing link: skip; else
    replace them by (a, d) and (c, b). Returns the rewired n × n 0/1 table (weights are dropped). O(swaps) time with
    a set of edges, O(m) memory.
    🔬 Technical: the double-edge swap Markov chain (Maslov and Sneppen 2002) on simple graphs with a fixed degree
    sequence; attempts that would create loops or multi-links are rejected, which keeps the chain's target uniform
    over simple graphs with that degree sequence. Ten swaps per link is a common heuristic for mixing, not a proven
    bound. Its expected link weight between i and j is close to k_i k_j / 2m, modularity's null, when degrees are
    small relative to √(2m).

    Hand-derived: the square 0–1, 1–2, 2–3, 3–0: every unit keeps degree 2 after any number of swaps, and a swap of
    0–1 with 2–3 gives 0–3 and 2–1 (no change of shape) or 0–2 and 1–3 (the crossed square); 4 links throughout.
    """
    G = _csr(A, binary=True)
    n = G.shape[0]
    r, c = G.nonzero()
    keep = r < c
    edges = [(int(a), int(b)) for a, b in zip(r[keep], c[keep])]
    m = len(edges)
    present = set(edges)
    rng = np.random.RandomState(seed)
    for _ in range(int(swaps_per_link * m)):
        e, f = rng.randint(m), rng.randint(m)
        if e == f:
            continue
        a, b = edges[e] if rng.rand() < 0.5 else edges[e][::-1]
        cc, d = edges[f] if rng.rand() < 0.5 else edges[f][::-1]
        new1, new2 = (min(a, d), max(a, d)), (min(cc, b), max(cc, b))
        if a == d or cc == b or new1 == new2 or new1 in present or new2 in present:
            continue
        present -= {edges[e], edges[f]}
        present |= {new1, new2}
        edges[e], edges[f] = new1, new2
    out = np.zeros((n, n))
    ij = np.array(edges, int).reshape(-1, 2)
    out[ij[:, 0], ij[:, 1]] = out[ij[:, 1], ij[:, 0]] = 1.0
    return out
