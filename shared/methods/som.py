"""shared.methods.som — the self-organising map from scratch (module 07, Clustering, 06; Kohonen 1982, 2001): a lattice
of nodes, rectangular or hexagonal, each holding a prototype in the data's space; a row's best-matching node; the
Gaussian neighbourhood on the lattice; Kohonen's online step and the batch map; linear (principal-component) and random
starts; the U-matrix and the lattice's edge lengths; quantisation and topographic error; naming nodes from labelled
rows; and regions read off the map by cutting its longest edges.

Nodes are numbered row by row: node r·cols + c sits in lattice row r, column c. Lattice coordinates: rectangular (c, r);
hexagonal (c + ½·(r mod 2), r·√3/2), so each inner node's six nearest neighbours lie at distance 1. Distances in the
data's space are Euclidean on whatever columns are passed: nothing here rescales. Memory: m × m lattice tables for m
nodes and an n × m distance table per pass; time O(n·m·p) per batch epoch for n rows of p columns."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial.distance import cdist

__all__ = ["lattice", "adjacency", "neighbourhood", "best_matching", "online_step", "batch_step", "linear_init",
           "random_init", "train", "u_matrix", "edges", "quantisation_error", "topographic_error", "label_nodes",
           "map_regions"]

SEED = 42
_TOL = 1e-9


def _2d(X):
    X = np.asarray(X, float)
    return X[:, None] if X.ndim == 1 else X


def lattice(rows: int, cols: int, kind: str = "hex") -> np.ndarray:
    """Lattice coordinates of rows × cols nodes → (rows·cols, 2), node r·cols + c in row r, column c.

    🗣️ Plain: the map is a sheet of small boxes laid out in rows, like seats in a lecture theatre. In a *rectangular*
    map each box touches four others (left, right, above, below); in a *hexagonal* map every other row is shifted half a
    box sideways, like a honeycomb, so each box touches six. This function gives each box its position on the sheet.
    💻 Developer: r, c = divmod(arange(rows·cols), cols); rect → (c, r); hex → (c + 0.5·(r mod 2), r·√3/2). O(m).
    🔬 Technical: the square lattice ℤ² and the triangular lattice (whose Voronoi cells are hexagons) with unit nearest-
    neighbour spacing; in the hexagonal case odd rows are offset by ½ and rows are √3/2 apart, so the six nearest
    neighbours of an inner node are all at distance 1.

    Hand-derived: lattice(2, 2, 'rect') = [[0, 0], [1, 0], [0, 1], [1, 1]]; lattice(2, 2, 'hex') = [[0, 0], [1, 0],
    [0.5, 0.866], [1.5, 0.866]] (√3/2 = 0.866…).
    """
    r, c = np.divmod(np.arange(rows * cols), cols)
    if kind == "rect":
        return np.c_[c, r].astype(float)
    if kind == "hex":
        return np.c_[c + 0.5 * (r % 2), r * np.sqrt(3) / 2]
    raise ValueError("kind must be 'rect' or 'hex'")


def adjacency(coords, radius: float = 1.0) -> np.ndarray:
    """Which nodes are lattice neighbours: True where 0 < lattice distance ≤ radius → (m, m) bool, symmetric.

    🗣️ Plain: which boxes touch. On a rectangular map, radius 1 means the four boxes left, right, above and below;
    radius √2 (about 1.41) adds the four corner boxes, eight in all. On a hexagonal map radius 1 gives six.
    💻 Developer: D = cdist(coords, coords); (D > 0) & (D ≤ radius + 1e-9). O(m²) time and memory.
    🔬 Technical: the lattice graph's adjacency at the given radius: the von Neumann neighbourhood (4) at 1 and the
    Moore neighbourhood (8) at √2 on the square lattice; the six nearest neighbours at 1 on the triangular lattice.
    Edge nodes have fewer neighbours.

    Hand-derived: on a 3 × 3 lattice the centre node 4 has 4 neighbours (rect, radius 1: nodes 1, 3, 5, 7), 8 (rect,
    radius √2) and 6 (hex, radius 1: nodes 1, 2, 3, 5, 7, 8).
    """
    D = cdist(_2d(coords), _2d(coords))
    return (D > 0) & (D <= radius + _TOL)


def neighbourhood(coords, sigma: float) -> np.ndarray:
    """Gaussian neighbourhood weights between every pair of nodes: h(j, k) = exp(−d(j, k)² / (2σ²)) → (m, m).

    🗣️ Plain: how strongly a box is pulled along when its neighbour learns from a patient: fully for the box itself,
    a little less for the boxes next to it, and hardly at all for boxes far across the sheet. σ (sigma), the *radius*,
    sets how far the pull reaches: at σ = 1 a touching box is pulled 0.61 as hard.
    💻 Developer: exp(−cdist(coords, coords, 'sqeuclidean') / (2σ²)). O(m²) time and memory.
    🔬 Technical: the Gaussian lattice kernel, positive everywhere (no cut-off), h(j, j) = 1; d is the Euclidean
    distance between lattice coordinates, not between prototypes.

    Hand-derived: two nodes 1 apart at σ = 1: h = e^(−1/2) = 0.6065; 2 apart: e^(−2) = 0.1353.
    """
    return np.exp(-cdist(_2d(coords), _2d(coords), "sqeuclidean") / (2.0 * sigma ** 2))


def best_matching(X, W, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Each row's k nearest prototypes → (index (n, k), distance (n, k)), nearest first; ties go to the lower node.

    🗣️ Plain: for each patient, the box whose stored profile is closest to theirs: their *best-matching node*. With
    k = 2, also the second closest.
    💻 Developer: D = cdist(X, W, 'sqeuclidean'); k times: j = argmin(D, 1), record j and √D[j], set D[j] = inf.
    O(n·m·p) time, O(n·m) memory.
    🔬 Technical: c(x) = argmin_j ‖x − w_j‖, the Voronoi cell of x among the prototypes; the k-nearest generalisation is
    used for the topographic error.

    Hand-derived: W = [[0], [1], [3]], X = [[0.4], [2.6]], k = 2: indices [[0, 1], [2, 1]], distances [[0.4, 0.6],
    [0.4, 1.6]].
    """
    D = cdist(_2d(X), _2d(W), "sqeuclidean")
    rows, idx, dist = np.arange(len(D)), [], []
    for _ in range(k):                        # k passes of argmin: exact, ties to the lower node, cheaper than a sort
        j = D.argmin(1)
        idx.append(j)
        dist.append(D[rows, j].copy())
        D[rows, j] = np.inf
    return np.stack(idx, 1), np.sqrt(np.stack(dist, 1))


def online_step(W, x, coords, alpha: float, sigma: float) -> tuple[np.ndarray, int]:
    """Kohonen's online update for one row x → (new prototypes, the best-matching node c).

    🗣️ Plain: show the map one patient. The closest box moves its profile a step of size α (alpha, the *learning
    rate*: 0.5 means halfway) towards the patient, and every other box moves too, by α times its pull (the
    neighbourhood weight), so boxes near the winner end up with similar profiles.
    💻 Developer: c = best_matching(x, W); h = exp(−‖coords − coords[c]‖² / 2σ²); W' = W + α·h[:, None]·(x − W). O(m·p).
    🔬 Technical: w_j(t + 1) = w_j(t) + α(t)·h_cj(t)·(x(t) − w_j(t)) (Kohonen 1982). With α and σ shrinking over time
    this is a stochastic approximation; it is not the gradient of any energy function in general (Erwin, Obermayer and
    Schulten 1992), though a variant with a modified winner rule is (Heskes 1999).

    Hand-derived: W = [[0], [1], [3]] on a 1 × 3 lattice, x = [2.6], α = 0.5, σ = 1: c = 2, weights h = (e^−2, e^−½, 1)
    = (0.135, 0.607, 1); new W = [[0.176], [1.485], [2.8]].
    """
    W = _2d(W)
    x = np.asarray(x, float).reshape(1, -1)
    c = int(best_matching(x, W)[0][0, 0])
    h = np.exp(-((_2d(coords) - _2d(coords)[c]) ** 2).sum(1) / (2.0 * sigma ** 2))
    return W + alpha * h[:, None] * (x - W), c


def batch_step(X, W, coords, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """One epoch of the batch map → (new prototypes, each row's best-matching node under the old prototypes).

    🗣️ Plain: instead of one patient at a time, every patient first finds their closest box; then each box's new
    profile becomes the average of all patients, each counted by how strongly their box pulls this one. A box with no
    patients of its own still moves, to the average of its neighbours' patients.
    💻 Developer: c = best_matching(X, W); N = bincount(c, m); S[k] = Σ_{i: c_i = k} x_i; H = neighbourhood(coords, σ);
    W' = (H @ S) / (H @ N)[:, None]. O(n·m·p + m²·p) time, O(n·m + m²) memory.
    🔬 Technical: Kohonen's batch map: w_j ← Σ_i h_{c(i), j} x_i / Σ_i h_{c(i), j}, the fixed-point equation of the
    online rule's expected update for a fixed winner assignment. With h(j, k) = 1[j = k] it is one Lloyd (k-means)
    iteration. The Gaussian kernel is positive, so every denominator is positive whenever n ≥ 1.

    Hand-derived: X = [[0], [1], [3], [4]], W = [[0], [1], [3]] on a 1 × 3 lattice, σ = 1: winners 0, 1, 2, 2; new W =
    [[0.828], [1.860], [2.774]] (node 0: (0 + 0.607·1 + 0.135·7) / (1 + 0.607 + 0.135·2) = 1.554 / 1.877).
    """
    X, W = _2d(X), _2d(W)
    c = best_matching(X, W)[0][:, 0]
    N = np.bincount(c, minlength=len(W)).astype(float)
    S = np.zeros_like(W)
    np.add.at(S, c, X)
    H = neighbourhood(coords, sigma)
    return (H @ S) / (H @ N)[:, None], c


def linear_init(X, coords) -> np.ndarray:
    """Prototypes spread over the plane of the data's first two principal components → (m, p).

    🗣️ Plain: before any learning, lay the sheet flat across the patients along the two directions in which they
    differ most, so the map starts roughly the right way round. The same patients always give the same start.
    💻 Developer: μ = mean(X); λ, V = top two eigenpairs of the covariance (divided by n), each eigenvector's largest
    entry made positive; lattice axes rescaled to [−1, 1], the longer one paired with the first component;
    W = μ + u₁·√λ₁·v₁ + u₂·√λ₂·v₂. O(n·p² + p³ + m·p).
    🔬 Technical: the linear initialisation of the SOM Toolbox (Vesanto et al. 2000): the lattice is mapped affinely onto
    the span of the leading two principal axes, ±1 standard deviation along each. Deterministic up to eigenvector sign,
    fixed here.

    Hand-derived: X = [[−1, 0], [1, 0], [0, 0.5], [0, −0.5]] (variances 0.5 and 0.125), a 1 × 3 rect lattice: W =
    [[−0.7071, 0], [0, 0], [0.7071, 0]].
    """
    X, P = _2d(X), _2d(coords)
    mu = X.mean(0)
    lam, V = np.linalg.eigh(np.cov(X.T, bias=True))
    lam, V = lam[::-1][:2], V[:, ::-1][:, :2]
    V = V * np.sign(V[np.abs(V).argmax(0), [0, 1]])
    span = np.ptp(P, 0)
    U = np.where(span > 0, (P - P.min(0)) / np.where(span > 0, span, 1) * 2 - 1, 0.0)
    ax = np.argsort(-span, kind="stable")                       # the longer lattice axis carries the first component
    return mu + sum(U[:, [ax[k]]] * np.sqrt(max(lam[k], 0.0)) * V[:, k] for k in range(2))


def random_init(X, m: int, seed: int = SEED) -> np.ndarray:
    """m distinct rows of X, chosen at random, as the starting prototypes → (m, p).

    🗣️ Plain: start each box's profile as a copy of a randomly chosen patient. Different seeds give different starts,
    which shows how much the finished map depends on where it began.
    💻 Developer: X[default_rng(seed).choice(n, m, replace=False)]. O(m·p).
    🔬 Technical: sampling without replacement from the empirical distribution; the lattice order is random at the
    start, and the neighbourhood's early wide radius has to untangle it.

    Hand-derived: random_init([[0], [1], [2]], 3, seed) is a permutation of [[0], [1], [2]] (every row once).
    """
    X = _2d(X)
    return X[np.random.default_rng(seed).choice(len(X), m, replace=False)].copy()


def train(X, coords, epochs: int = 20, sigma0: float | None = None, sigma1: float = 1.0, init="linear",
          seed: int = SEED) -> dict:
    """The batch map over a shrinking radius → dict(W, bmu, sigma, qe): final prototypes, each row's best-matching node
    under them, the radius used at each epoch, and the quantisation error after each epoch.

    🗣️ Plain: repeat the batch step many times. Early on the radius is wide, so the whole sheet moves together and
    finds its rough shape; it then shrinks, so each box settles on its own patch of patients while staying close to its
    neighbours. *init* says where the boxes start: 'linear' (laid flat along the two main directions), 'random' (copies
    of random patients) or a given table.
    💻 Developer: W = init; for t in 0..epochs − 1: σ_t = σ0 + (σ1 − σ0)·t / (epochs − 1); W = batch_step(X, W, coords,
    σ_t). σ0 defaults to max(1/4 of the lattice's longest extent, σ1). O(epochs·n·m·p).
    🔬 Technical: Kohonen's batch map with a linearly decreasing Gaussian radius and no learning rate. For a fixed σ
    the batch map is a fixed-point iteration; this code claims no convergence guarantee for the shrinking schedule, so
    the schedule is fixed in advance rather than run to a tolerance. As σ → 0 it becomes Lloyd's k-means.

    Hand-derived: X = [[0], [1], [3], [4]], a 1 × 3 lattice, init [[0], [1], [3]], one epoch at σ = 1: W = [[0.828],
    [1.860], [2.774]] (one batch step).
    """
    X, P = _2d(X), _2d(coords)
    if isinstance(init, str):
        W = linear_init(X, P) if init == "linear" else random_init(X, len(P), seed)
    else:
        W = _2d(init).copy()
    if sigma0 is None:
        sigma0 = max(np.ptp(P, 0).max() / 4.0, sigma1)
    sig = np.full(1, float(sigma1)) if epochs == 1 else np.linspace(sigma0, sigma1, epochs)
    qe = []
    for s in sig:
        W, _ = batch_step(X, W, P, s)
        qe.append(quantisation_error(X, W))
    return {"W": W, "bmu": best_matching(X, W)[0][:, 0], "sigma": sig, "qe": np.array(qe)}


def u_matrix(W, A) -> np.ndarray:
    """Each node's U-height: the mean distance from its prototype to its lattice neighbours' prototypes → (m,).

    🗣️ Plain: for each box, how different its profile is from the boxes touching it, on average. Low means the box sits
    in a valley among similar boxes, likely inside one kind of patient; high means it sits on a ridge between different
    kinds. Painted as a map, this is the *U-matrix* (unified distance matrix).
    💻 Developer: D = cdist(W, W); U[j] = mean(D[j, A[j]]). O(m²·p) time, O(m²) memory.
    🔬 Technical: Ultsch and Siemon's (1990) U-matrix in its per-node form: U(j) = mean_{k ∈ N(j)} ‖w_j − w_k‖ with
    N(j) the lattice neighbours under A. Large U marks prototypes far apart in data space but adjacent on the lattice:
    a gap in density between them, or a fold of the map.

    Hand-derived: W = [[0], [1], [3]] on a 1 × 3 lattice: U = [1, 1.5, 2].
    """
    W = _2d(W)
    D = cdist(W, W)
    A = np.asarray(A, bool)
    return np.array([D[j, A[j]].mean() if A[j].any() else np.nan for j in range(len(W))])


def edges(W, A) -> tuple[np.ndarray, np.ndarray]:
    """The lattice's edges, each pair once (j < k), and the distance between their prototypes → (pairs (e, 2),
    lengths (e,)).

    🗣️ Plain: every pair of touching boxes, and how different their profiles are: the raw material of the U-matrix.
    💻 Developer: j, k = nonzero(triu(A)); ‖W[j] − W[k]‖. O(e·p).
    🔬 Technical: the edge set of the lattice graph with Euclidean edge weights in data space; U(j) is the mean weight
    of the edges at j.

    Hand-derived: W = [[0], [1], [3]] on a 1 × 3 lattice: pairs [[0, 1], [1, 2]], lengths [1, 2].
    """
    W = _2d(W)
    j, k = np.nonzero(np.triu(np.asarray(A, bool), 1))
    return np.c_[j, k], np.linalg.norm(W[j] - W[k], axis=1)


def quantisation_error(X, W) -> float:
    """Mean distance from each row to its best-matching prototype.

    🗣️ Plain: on average, how far a patient is from the profile of the box they land in. Smaller means the boxes
    describe the patients more closely.
    💻 Developer: mean(best_matching(X, W)[1][:, 0]). O(n·m·p).
    🔬 Technical: QE = (1/n)·Σ_i ‖x_i − w_{c(x_i)}‖ (not squared). More nodes lower it on the fitted rows; on new rows it
    measures how well the prototypes cover the distribution.

    Hand-derived: W = [[0], [1], [3]], X = [[0.4], [2.6]]: (0.4 + 0.4) / 2 = 0.4.
    """
    return float(best_matching(X, W)[1][:, 0].mean())


def topographic_error(X, W, A) -> float:
    """Share of rows whose nearest and second-nearest prototypes are not lattice neighbours under A.

    🗣️ Plain: the share of patients whose closest box and second-closest box do not touch on the sheet: places where
    the map has had to tear or fold to fit the patients. 0 means the order of the boxes matches the patients
    everywhere it was checked.
    💻 Developer: idx = best_matching(X, W, 2)[0]; 1 − mean(A[idx[:, 0], idx[:, 1]]). O(n·m·p).
    🔬 Technical: TE = (1/n)·Σ_i 1[c₁(x_i) and c₂(x_i) not adjacent] (Kiviluoto 1996). It depends on A: the same map
    scores lower when more pairs count as adjacent (8 against 4 on a square lattice), so lattices with different
    neighbour counts are not on one scale.

    Hand-derived: W = [[0], [1], [3]] on a 1 × 3 lattice, X = [[0.4], [2.6]], nodes 0 and 2 not adjacent: both rows'
    two nearest are neighbours (0, 1 and 2, 1): TE = 0; with W = [[0], [3], [1]], the row 0.4 has nearest 0 and 2: TE = 0.5.
    """
    idx = best_matching(X, W, 2)[0]
    return float(1.0 - np.asarray(A, bool)[idx[:, 0], idx[:, 1]].mean())


def label_nodes(W, X, y, n_classes: int | None = None) -> dict:
    """Name each node from labelled rows → dict(labels, purity, n, counts): the commonest label among the rows whose
    best-matching node it is (ties to the lower label), the share of its rows with that label (NaN if none), its row
    count and its per-label counts. A node no row chose takes the label of the row nearest its prototype.

    🗣️ Plain: once the map is made, read the patients who landed in each box and name the box after the commonest
    kind among them; its *purity* is the share of its patients of that kind. An empty box is named after the single
    patient closest to its profile. A new patient is then named after the box they land in.
    💻 Developer: c = best_matching(X, W); counts[c, y] += 1; labels = argmax(counts, 1); purity = max/sum; empty →
    y[argmin_i ‖x_i − w_j‖]. O(n·m·p) time, O(m·K) memory for K labels.
    🔬 Technical: a nearest-prototype classifier whose prototypes come from an unsupervised fit and whose labels come
    from a majority vote in each Voronoi cell; the purity is the empirical P(label | cell) of the winning label on the
    rows used to name the map, an in-sample estimate.

    Hand-derived: W = [[0], [1], [3]], X = [[0.1], [0.2], [0.9], [1.2]], y = [0, 1, 1, 1]: node 0 holds labels 0, 1 →
    tie, label 0, purity 0.5; node 1 holds 1, 1 → label 1, purity 1; node 2 is empty → nearest row 1.2 → label 1.
    """
    W, X, y = _2d(W), _2d(X), np.asarray(y, int)
    K = int(y.max()) + 1 if n_classes is None else int(n_classes)
    c = best_matching(X, W)[0][:, 0]
    counts = np.zeros((len(W), K))
    np.add.at(counts, (c, y), 1)
    n = counts.sum(1)
    labels = counts.argmax(1)
    empty = n == 0
    if empty.any():
        labels[empty] = y[best_matching(W[empty], X)[0][:, 0]]
    with np.errstate(invalid="ignore", divide="ignore"):
        purity = np.where(empty, np.nan, counts.max(1) / np.where(empty, 1, n))
    return {"labels": labels, "purity": purity, "n": n.astype(int), "counts": counts.astype(int)}


def map_regions(W, A, k: int) -> np.ndarray:
    """Split the map into k regions by cutting the k − 1 longest edges of the lattice's minimum spanning tree (edge
    length = prototype distance) → each node's region 0..k−1, numbered by the lowest node in each.

    🗣️ Plain: read the U-matrix as a landscape and cut along its highest ridges until the sheet falls into k pieces;
    the boxes in one piece are one region. Only the map is used, never the patients' labels.
    💻 Developer: T = minimum_spanning_tree(lattice graph weighted by edges(W, A)); drop its k − 1 longest edges;
    connected_components. O(e log e) for e lattice edges.
    🔬 Technical: single linkage restricted to the lattice graph: the regions are the components left when every edge
    longer than the (k − 1)-th longest MST edge is removed. It finds valleys separated by ridges, but a single outlying
    node joined by long edges can become a region on its own.

    Hand-derived: W = [[0], [1], [3], [3.5]] on a 1 × 4 lattice, k = 2: edge lengths 1, 2, 0.5; cut the 2: regions
    [0, 0, 1, 1].
    """
    pairs, d = edges(W, A)
    m = len(_2d(W))
    G = csr_matrix((d + _TOL, (pairs[:, 0], pairs[:, 1])), shape=(m, m))   # + tol keeps zero-length edges in the graph
    T = minimum_spanning_tree(G).tocoo()
    keep = np.argsort(-T.data, kind="stable")[k - 1:]
    G2 = csr_matrix((T.data[keep], (T.row[keep], T.col[keep])), shape=(m, m))
    _, lab = connected_components(G2, directed=False)
    _, first = np.unique(lab, return_index=True)
    return np.argsort(np.argsort(first))[lab]
