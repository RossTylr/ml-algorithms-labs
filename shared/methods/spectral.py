"""shared.methods.spectral — spectral clustering from scratch (module 07, Clustering, 05): the similarity graph built
three ways (fully connected Gaussian, with a global width or with each patient's own width; k-nearest neighbours,
plain or mutual; an eps-neighbourhood, with the smallest eps that connects every patient), the three graph
Laplacians (unnormalised, random-walk, symmetric), the spectral embedding and k-means in it, the Nyström rule that
places new patients without refitting, and the cut a grouping makes in the graph (cut weight, its share, Ncut and
RatioCut).

A graph here is a symmetric n × n weight table W with a zero diagonal, weights in [0, 1]; the degree of a row is its
weight sum. A row whose degree is at most TINY has no usable edge: it is *isolated*, left out of the eigenproblem and
labelled −1 (no group). Every function holds n × n tables: O(n²) memory (8·n² bytes, 8 MB at 1,000 patients); the
eigenproblem asks only for the bottom k eigenpairs of a dense symmetric matrix (LAPACK via scipy.linalg.eigh), O(n³)
time in the worst case. Distances are Euclidean on whatever columns are passed: nothing here rescales."""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial.distance import cdist

from . import clustering as _cu

__all__ = ["gaussian_affinity", "local_scaling_affinity", "knn_graph", "epsilon_graph", "mst_epsilon", "laplacian",
           "spectral_embedding", "spectral_clustering", "spectral_predict", "cut_scores", "graph_summary"]

SEED = 42
TINY = 1e-100   # a degree at or below this is treated as no edge: below it D^(−1/2) cannot be formed safely
KINDS = ("unnormalised", "random_walk", "symmetric")


def _xy(X, Y):
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    if Y is None:
        return X, None
    Y = np.asarray(Y, float)
    return X, (Y[:, None] if Y.ndim == 1 else Y)


def _kth(X, k: int) -> np.ndarray:
    """Each row's distance to its k-th nearest other row."""
    D = cdist(X, X)
    np.fill_diagonal(D, np.inf)
    return np.partition(D, k - 1, axis=1)[:, k - 1]


def gaussian_affinity(X, sigma: float, Y=None) -> np.ndarray:
    """Fully connected Gaussian similarity: w = exp(−‖x − y‖² / (2σ²)) between every pair of rows (diagonal 0), or,
    with Y, from each row of Y (new patients) to each row of X.

    🗣️ Plain: every pair of patients is linked, and the link is strong when they sit close on the chart and fades
    fast as they move apart. *σ (sigma)* is the reach of the fade: at a distance of one σ the link keeps 61% of its
    strength, at two σ 14%, at three σ 1%. A patient's links to everyone else are their *similarities*.
    💻 Developer: W = exp(−cdist(X, X, 'sqeuclidean') / (2σ²)); fill_diagonal(W, 0). With Y: exp(−cdist(Y, X)² /
    (2σ²)), shape (len(Y), len(X)). O(n²·p) time, O(n²) memory.
    🔬 Technical: the heat (RBF) kernel k(x, y) = exp(−‖x − y‖²/(2σ²)), positive definite; the graph is complete,
    and connected for every σ > 0 except where exp underflows (distance beyond about 38.6σ gives exactly 0 in double
    precision). As σ → 0 every row becomes isolated; as σ → ∞ every weight tends to 1.

    Hand-derived: X = [[0], [1], [3]], σ = 1: w(0, 1) = exp(−0.5) = 0.606531, w(0, 3) = exp(−4.5) = 0.011109,
    w(1, 3) = exp(−2) = 0.135335; the diagonal is 0.
    """
    X, Y = _xy(X, Y)
    W = np.exp(-cdist(X if Y is None else Y, X, "sqeuclidean") / (2.0 * sigma ** 2))
    if Y is None:
        np.fill_diagonal(W, 0.0)
    return W


def local_scaling_affinity(X, k: int = 7, Y=None) -> np.ndarray:
    """Gaussian similarity with each patient's own width (Zelnik-Manor and Perona 2004): w = exp(−‖x − y‖² /
    (σ_x σ_y)), σ_x the distance from x to its k-th nearest other row of X. With Y, σ_y is y's distance to its k-th
    nearest row of X.

    🗣️ Plain: instead of one reach σ for everyone, each patient gets their own: the distance to their 7th-nearest
    neighbour. A patient in a crowd has a short reach and one out on their own a long one, and a link between two
    patients uses both of their reaches.
    💻 Developer: s = k-th nearest distance per row; W = exp(−D² / outer(s, s)); fill_diagonal(W, 0). With Y: s_Y
    from cdist(Y, X) (the k-th smallest of each row). O(n²·p) time, O(n²) memory.
    🔬 Technical: self-tuning spectral clustering's local scaling, A_ij = exp(−d²(x_i, x_j)/(σ_i σ_j)), σ_i =
    d(x_i, x_i^(k)), k = 7 in the original. Note the denominator is σ_iσ_j, not 2σ²: with σ_i = σ_j = σ the weights
    are those of gaussian_affinity at width σ/√2. Symmetric; it adapts the scale to local density, so it assumes
    phenotypes are separated by gaps wider than the local k-th neighbour distance.

    Hand-derived: X = [[0], [1], [3]], k = 1: σ = 1, 1, 2; w(0, 1) = exp(−1/1) = 0.367879, w(0, 3) = exp(−9/2) =
    0.011109, w(1, 3) = exp(−4/2) = 0.135335.
    """
    X, Y = _xy(X, Y)
    s = _kth(X, k)
    if Y is None:
        W = np.exp(-cdist(X, X, "sqeuclidean") / np.outer(s, s))
        np.fill_diagonal(W, 0.0)
        return W
    D = cdist(Y, X)
    sy = np.partition(D, k - 1, axis=1)[:, k - 1]
    return np.exp(-D ** 2 / np.outer(sy, s))


def knn_graph(X, k: int = 10, mutual: bool = False, Y=None) -> np.ndarray:
    """k-nearest-neighbour graph with weights 1: rows i and j are linked when either is among the other's k nearest
    (mutual=False), or when each is (mutual=True). With Y, a new row y is linked to its k nearest rows of X (and, if
    mutual, only to those that would count y among their own k nearest: ‖y − x‖ < x's k-th nearest distance in X).

    🗣️ Plain: each patient names their k closest patients. In the *k-nearest-neighbour graph* two patients are
    linked if either named the other; in the *mutual* graph, only if both named each other. Every patient names
    someone, so no one is left out of the plain graph; in the mutual graph a patient whom nobody they named named
    back has no link at all.
    💻 Developer: idx = argsort(D, 1)[:, :k] (self excluded); A[i, idx[i]] = 1; A = A | Aᵀ (or A & Aᵀ). New rows:
    A_new[y, argsort(D_yX)[:k]] = 1, then (mutual) & (D_yX < kth(X)). O(n² log n) time here, O(n²) memory.
    🔬 Technical: the symmetric and mutual kNN graphs of von Luxburg (2007), unweighted. Ties at the k-th distance
    are broken by row order. The plain graph has minimum degree k; the mutual graph has maximum degree k and may
    be disconnected or hold isolated rows.

    Hand-derived: X = [[0], [1], [3], [7]], k = 1: nearest neighbours 1, 0, 1, 2; plain edges {0,1}, {1,2}, {2,3};
    mutual only {0,1}, so rows 2 and 3 are isolated. New row [2.4], k = 1: linked to row 2 (distance 0.6); mutual:
    row 2's own nearest distance is 2, and 0.6 < 2, so also linked.
    """
    X, Y = _xy(X, Y)
    n = len(X)
    D = cdist(X, X)
    np.fill_diagonal(D, np.inf)
    if Y is None:
        A = np.zeros((n, n), bool)
        A[np.arange(n)[:, None], np.argsort(D, axis=1, kind="stable")[:, :k]] = True
        A = (A & A.T) if mutual else (A | A.T)
        return A.astype(float)
    Dy = cdist(Y, X)
    A = np.zeros(Dy.shape, bool)
    A[np.arange(len(Y))[:, None], np.argsort(Dy, axis=1, kind="stable")[:, :k]] = True
    if mutual:
        A &= Dy < np.partition(D, k - 1, axis=1)[:, k - 1][None, :]
    return A.astype(float)


def epsilon_graph(X, eps: float, Y=None) -> np.ndarray:
    """eps-neighbourhood graph with weights 1: rows within distance eps are linked (a row is not linked to itself).
    With Y, each new row is linked to the rows of X within eps.

    🗣️ Plain: draw a circle of radius eps round each patient and link them to everyone inside it. One radius for
    the whole chart: in a crowded part a patient gets many links, out on their own perhaps none.
    💻 Developer: A = cdist(X, X) ≤ eps; fill_diagonal(A, False). O(n²·p) time, O(n²) memory.
    🔬 Technical: the eps-neighbourhood (unit-disk) graph of von Luxburg (2007), unweighted; degree is a box-kernel
    density estimate times n·(area of the disk). Connected iff eps is at least the longest edge of the Euclidean
    minimum spanning tree (mst_epsilon).

    Hand-derived: X = [[0], [1], [3], [7]], eps 2: edges {0,1}, {1,2}; row 3 is isolated. New row [6], eps 2: linked
    to row 3 only.
    """
    X, Y = _xy(X, Y)
    A = cdist(X if Y is None else Y, X) <= eps
    if Y is None:
        np.fill_diagonal(A, False)
    return A.astype(float)


def mst_epsilon(X) -> float:
    """The smallest eps that links every row into one connected eps-graph: the longest edge of the Euclidean minimum
    spanning tree.

    🗣️ Plain: grow the circles round every patient together until there is a chain of links from anyone to
    anyone; the radius at which that first happens is this eps. One far-off patient alone can make it large.
    💻 Developer: T = minimum_spanning_tree(cdist(X, X)); return T.max(). O(n²) time and memory (dense Prim).
    🔬 Technical: the eps-graph is connected iff eps ≥ max edge of the MST (the bottleneck property of minimum
    spanning trees); von Luxburg (2007) suggests this eps as the smallest connected choice. Duplicate rows give a
    zero-length edge that the sparse MST drops; they do not change the maximum.

    Hand-derived: X = [[0], [1], [3], [7]]: MST edges 1, 2, 4, so eps = 4.
    """
    X, _ = _xy(X, None)
    return float(minimum_spanning_tree(cdist(X, X)).max())


def laplacian(W, kind: str = "symmetric") -> np.ndarray:
    """Graph Laplacian of a weight table: 'unnormalised' L = D − W; 'random_walk' L = I − D⁻¹W; 'symmetric' L = I −
    D^(−1/2) W D^(−1/2). An isolated row (degree 0) gets a zero row and column in the normalised forms.

    🗣️ Plain: a table that measures how much a set of numbers, one per patient, changes across the links of the
    graph. Give linked patients similar numbers and the Laplacian scores it low; give strongly linked patients
    different numbers and it scores high. The *unnormalised* form counts every link at face value; the two
    *normalised* forms first divide by how much linking each patient has in total (their *degree*), so a crowded
    patient and a lonely one count alike.
    💻 Developer: d = W.sum(1); L = diag(d) − W; L_rw = I − W / d[:, None]; L_sym = I − W / sqrt(outer(d, d)).
    O(n²) time and memory.
    🔬 Technical: fᵀLf = ½ Σ_ij w_ij (f_i − f_j)²; fᵀL_sym f = ½ Σ_ij w_ij (f_i/√d_i − f_j/√d_j)². L and L_sym are
    symmetric positive semi-definite; L_rw = D^(−1/2) L_sym D^(1/2) has the same eigenvalues as L_sym, with
    eigenvectors u = D^(−1/2) v. The multiplicity of eigenvalue 0 is the number of connected components (von
    Luxburg 2007, Propositions 2–4). The isolated-row convention matches scipy.sparse.csgraph.laplacian(normed=True).

    Hand-derived: the path 0–1–2–3 with weights 1, 0.1, 1: d = 1, 1.1, 1.1, 1; L = [[1, −1, 0, 0], [−1, 1.1, −0.1,
    0], [0, −0.1, 1.1, −1], [0, 0, −1, 1]], eigenvalues 0, (2.2 − √4.04)/2 = 0.095012, 2, (2.2 + √4.04)/2 = 2.104988.
    """
    W = np.asarray(W, float)
    d = W.sum(1)
    if kind == "unnormalised":
        return np.diag(d) - W
    ok = d > 0
    if kind == "symmetric":
        r = np.where(ok, 1.0 / np.sqrt(np.where(ok, d, 1.0)), 0.0)
        return np.diag(ok.astype(float)) - r[:, None] * W * r[None, :]
    if kind == "random_walk":
        r = np.where(ok, 1.0 / np.where(ok, d, 1.0), 0.0)
        return np.diag(ok.astype(float)) - r[:, None] * W
    raise ValueError(f"kind must be one of {KINDS}")


def spectral_embedding(W, k: int, kind: str = "symmetric", n_values: int | None = None) -> dict:
    """The k-column spectral embedding → dict(U, values, degree, isolated, raw). U's rows are the patients'
    coordinates (NaN for isolated rows): 'unnormalised', the bottom k eigenvectors of L; 'random_walk', the bottom k
    generalised eigenvectors of L u = λ D u (Shi and Malik 2000), u = D^(−1/2) v; 'symmetric', the bottom k
    eigenvectors v of L_sym with each row scaled to length 1 (Ng, Jordan and Weiss 2002). values are the bottom
    n_values (default k) eigenvalues; raw is u for the normalised kinds (used to place new patients).

    🗣️ Plain: find the k ways of giving every patient a number that change least across the graph's links: the
    first gives everyone the same number; the next ones change only where few links join one part of the graph to
    another. Each patient's k numbers are their new coordinates. Patients joined by chains of strong links end up
    sitting together, however curved the chain was on the original chart, so a straight-line grouping in the new
    coordinates can separate shapes that no straight line could separate before.
    💻 Developer: drop isolated rows; L = laplacian(W, kind) ('random_walk' is solved through L_sym, which has the
    same eigenvalues); vals, V = scipy.linalg.eigh(L, subset_by_index=[0, m − 1]); U = V[:, :k] (unnormalised), V /
    sqrt(d) (random walk), V / ‖row‖ (symmetric). O(n³) worst case for the dense solver, O(n²) memory.
    🔬 Technical: min over f ⊥ (lower eigenvectors) of the Rayleigh quotient fᵀLf / fᵀf (or fᵀLf / fᵀDf for the
    generalised problem). With c connected components, eigenvalue 0 has multiplicity c and the eigenvectors are
    combinations of the component indicators (times D^(1/2) for L_sym), so with c = k and no edges between
    phenotypes the rows take k distinct values. Eigenvectors are defined up to sign (and up to rotation within a
    repeated eigenvalue), which a k-means on the rows does not see. Isolated rows are dropped first because their
    D^(−1/2) is undefined. With more pieces than k, a row can be 0 in all k vectors; 'symmetric' leaves it at 0.

    Hand-derived: the path 0–1–2–3 with weights 1, 0.1, 1, k = 2, 'unnormalised': values 0 and 0.095012; the second
    column is ∝ (1, 0.904988, −0.904988, −1) (from u₁ = (1 − λ)u₀), so its sign splits {0, 1} from {2, 3}.
    """
    W = np.asarray(W, float)
    d_all = W.sum(1)
    iso = d_all <= TINY
    keep = np.flatnonzero(~iso)
    Wk = W[np.ix_(keep, keep)]
    d = Wk.sum(1)
    m = max(n_values or k, k)
    if kind == "unnormalised":
        vals, V = eigh(laplacian(Wk, "unnormalised"), subset_by_index=[0, m - 1])
        Uk, raw = V[:, :k], V[:, :k]
    elif kind in ("random_walk", "symmetric"):
        vals, V = eigh(laplacian(Wk, "symmetric"), subset_by_index=[0, m - 1])
        raw = V[:, :k] / np.sqrt(d)[:, None]
        if kind == "random_walk":
            Uk = raw
        else:
            nr = np.linalg.norm(V[:, :k], axis=1, keepdims=True)
            Uk = V[:, :k] / np.where(nr > 0, nr, 1.0)    # an all-zero row (outside every piece the k vectors cover) stays at 0
    else:
        raise ValueError(f"kind must be one of {KINDS}")
    U = np.full((len(W), k), np.nan)
    R = np.full((len(W), k), np.nan)
    U[keep], R[keep] = Uk, raw
    return {"U": U, "values": vals, "degree": d_all, "isolated": iso, "raw": R, "kind": kind}


def spectral_clustering(W, k: int, kind: str = "symmetric", n_init: int = 10, seed: int = SEED,
                        n_values: int | None = None) -> dict:
    """Spectral clustering → the spectral_embedding dict plus labels (−1 for isolated rows), centres (in the
    embedding), inertia: k-means (best of n_init k-means++ starts) on the rows of the k-column embedding.

    🗣️ Plain: build the graph, move every patient to their new coordinates (the spectral embedding), then group them
    there with k-means: each patient joins the nearest of k centres, the centres move to their patients' average,
    and the two steps repeat. The number of groups, k, is given, not found.
    💻 Developer: E = spectral_embedding(W, k, kind); f = clustering.kmeans(E['U'][~iso], k, n_init=n_init,
    seed=seed); labels[~iso] = f['labels'], labels[iso] = −1. Cost dominated by the eigenproblem.
    🔬 Technical: the relaxation of a balanced graph cut: RatioCut for 'unnormalised', Ncut for the normalised kinds
    (von Luxburg 2007, section 5); k-means rounds the relaxed real-valued solution back to a partition, so the result
    is not the exact minimum cut. Consistency as n grows holds for the normalised kinds under mild conditions but can
    fail for the unnormalised one when the bottom eigenvalues fall inside the range of degrees (von Luxburg, Belkin
    and Bousquet 2008).

    Hand-derived: the path 0–1–2–3 with weights 1, 0.1, 1, k = 2: every kind gives the groups {0, 1} and {2, 3}.
    """
    E = spectral_embedding(W, k, kind, n_values)
    ok = ~E["isolated"]
    f = _cu.kmeans(E["U"][ok], k, n_init=n_init, seed=seed)
    labels = np.full(len(ok), -1)
    labels[ok] = f["labels"]
    E.update(labels=labels, centres=f["centres"], inertia=f["inertia"])
    return E


def spectral_predict(W_new, fit: dict) -> np.ndarray:
    """Place new rows into a fitted spectral clustering without refitting: extend the embedding by the Nyström rule,
    then take the nearest k-means centre. W_new is (new rows × fitted rows), built by the same graph rule. A new row
    with no edge to a fitted row (or, for 'unnormalised', degree at or below the k-th eigenvalue) gets −1.

    🗣️ Plain: a new patient's coordinates are the weighted average of the coordinates of the past patients they are
    linked to, stronger links counting more (with a small correction for each coordinate). They then join the group
    whose centre is nearest in the new coordinates. The past patients' groups do not change.
    💻 Developer: d = W_new.sum(1); 'unnormalised': E = W_new @ U / (d − λ); 'random_walk': E = W_new @ U / (d·(1 −
    λ)); 'symmetric': the random-walk rule on raw u, then each row scaled to length 1; labels = argmin over centres of
    ‖E − c‖. O(m·n·k) time.
    🔬 Technical: each eigen-equation read as an interpolation formula (Bengio et al. 2004): L u = λu gives u_i =
    Σ_j w_ij u_j / (d_i − λ); L_rw u = λu gives u_i = Σ_j w_ij u_j / (d_i(1 − λ)); for L_sym, v = D^(1/2)u and the row
    scaling removes D^(1/2). Applied to a fitted row with its own weights, each formula returns that row's
    coordinates exactly, so placing the fitted patients reproduces their labels.

    Hand-derived: the path 0–1–2–3 with weights 1, 0.1, 1, k = 2, 'random_walk': a new row linked to row 0 alone
    (weight 1) takes row 0's coordinates divided by (1 − λ) per column and joins group of row 0; placing the four
    fitted rows with W itself returns their own labels.
    """
    W_new = np.asarray(W_new, float)
    k = fit["U"].shape[1]
    lam = fit["values"][:k]
    ok_fit = ~fit["isolated"]
    Wn = W_new[:, ok_fit]
    d = Wn.sum(1)
    out = np.full(len(Wn), -1)
    kind = fit["kind"]
    if kind == "unnormalised":
        ok = d - lam.max() > TINY
        E = (Wn[ok] @ fit["U"][ok_fit]) / (d[ok, None] - lam[None, :])
    else:
        ok = d > TINY
        E = (Wn[ok] @ fit["raw"][ok_fit]) / (d[ok, None] * (1.0 - lam[None, :]))
        if kind == "symmetric":
            nr = np.linalg.norm(E, axis=1, keepdims=True)
            E = E / np.where(nr > 0, nr, 1.0)
    if ok.any():
        out[ok] = cdist(E, fit["centres"]).argmin(1)
    return out


def cut_scores(W, labels) -> dict:
    """How much graph weight a grouping cuts → dict(cut, share, ncut, ratio_cut): cut = Σ of w_ij over pairs i < j in
    different groups; share = cut ÷ total weight over pairs i < j; ncut = Σ over groups A of cut(A, rest)/vol(A);
    ratio_cut = Σ over groups of cut(A, rest)/|A|. Every distinct label is a group; groups of volume 0 add nothing to
    ncut.

    🗣️ Plain: the *cut* is the total strength of the links a grouping breaks, links joining patients put in
    different groups. Its *share* is the cut as a fraction of all link strength. Spectral clustering looks for a
    grouping with a small cut that is not lopsided: *Ncut* divides each group's broken links by the group's total
    link strength (its *volume*), *RatioCut* by its number of patients, so cutting off a handful of patients is not
    cheap.
    💻 Developer: B = labels[:, None] != labels[None, :]; cut = W[B].sum()/2; per group A: c_A = W[A][:, ~A].sum(),
    vol_A = W[A].sum(). O(n²) time.
    🔬 Technical: Ncut (Shi and Malik 2000) and RatioCut (Hagen and Kahng 1992) as in von Luxburg (2007), eqs. (2)–(3),
    each counting cut(A, Ā) once per side. Spectral clustering minimises a real-valued relaxation of these, not the
    discrete objectives themselves, so a partition it returns need not have the smallest Ncut available.

    Hand-derived: the path 0–1–2–3 with weights 1, 0.1, 1, labels 0, 0, 1, 1: cut 0.1, total 2.1, share 0.047619,
    volumes 2.1 and 2.1, ncut 0.1/2.1 · 2 = 0.095238, ratio_cut 0.1/2 · 2 = 0.1.
    """
    W = np.asarray(W, float)
    labels = np.asarray(labels)
    B = labels[:, None] != labels[None, :]
    cut, total = W[B].sum() / 2.0, W.sum() / 2.0
    ncut = rcut = 0.0
    for g in np.unique(labels):
        A = labels == g
        c = W[np.ix_(A, ~A)].sum()
        vol = W[A].sum()
        ncut += c / vol if vol > 0 else 0.0
        rcut += c / A.sum()
    return {"cut": float(cut), "share": float(cut / total) if total > 0 else 0.0, "ncut": float(ncut),
            "ratio_cut": float(rcut)}


def graph_summary(W) -> dict:
    """Connectivity of a graph → dict(components, isolated, largest, degree_min, degree_median): how many pieces,
    how many rows with no edge (degree at most TINY), the size of the biggest piece, and the degrees.

    🗣️ Plain: count the separate pieces of the graph (patients who can reach each other by a chain of links form one
    piece), the patients with no link at all, and how many patients the biggest piece holds.
    💻 Developer: scipy.sparse.csgraph.connected_components(W > 0); isolated = W.sum(1) ≤ TINY. O(n²) time.
    🔬 Technical: the number of components equals the multiplicity of eigenvalue 0 of L (and of L_sym, isolated rows
    included under the zero-row convention). Weights that underflow to exactly 0 are absent edges.

    Hand-derived: X = [[0], [1], [3], [7]] mutual 1-nearest-neighbour graph (edge {0,1} only): components 3, isolated
    2, largest 2, degree_min 0, degree_median 0.5.
    """
    W = np.asarray(W, float)
    d = W.sum(1)
    c, lab = connected_components(W > 0, directed=False)
    return {"components": int(c), "isolated": int((d <= TINY).sum()), "largest": int(np.bincount(lab).max()),
            "degree_min": float(d.min()), "degree_median": float(np.median(d))}
