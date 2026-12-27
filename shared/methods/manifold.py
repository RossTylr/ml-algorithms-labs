"""shared.methods.manifold — t-SNE and UMAP from scratch (module 08, Dimensionality Reduction, 03 Manifold Learning):
the perplexity search that gives each patient its own neighbourhood width, t-SNE's joint affinities, its cost and
gradient, the optimiser (early exaggeration, momentum, per-coordinate gains), and a rule that places new patients on a
finished map without moving it; UMAP's per-patient distance offsets and widths, its fuzzy neighbour graph, the curve
behind min_dist, the epoch-sampled optimiser with negative sampling, and its own placement rule for new patients; two
read-outs of a finished map, the share of each patient's nearest neighbours the map kept and each group's spread.
Then the spectral and distance-table family: geodesic distances along a neighbour graph, classical (Torgerson) MDS
and its rule for placing new patients from their distances alone, Isomap (MDS on geodesic distances), locally linear
embedding (reconstruction weights, the embedding, and placement), Laplacian eigenmaps with binary or heat-kernel
weights and their Nyström placement; a Shepard read-out (stress after the best single scale, and rank agreement)
and the mutual-nearest-neighbour alignment between several maps of the same patients (Huh et al. 2024).
Added for 08.03.04 (random projections): a Gaussian or sparse random projection matrix and its use, the
Johnson–Lindenstrauss bound on how many random dimensions n patients need, the exact law of a pair's squared-distance
ratio under a Gaussian projection and the share of pairs it keeps within 1 ± ε, every pair's squared-distance ratio
after any map, the overlap of two neighbour lists, and the factor by which a map multiplies a covariance's spread.

Distances are Euclidean on whatever columns are passed (here, a patch's 256 brightness values): nothing here rescales.
t-SNE holds n × n tables, O(n²) memory (8·n² bytes, 8 MB at 1,000 patients) and O(n²) time per iteration (exact, no
Barnes–Hut tree). UMAP holds an n × n distance table once, to find the neighbours, then works on the ~n·k edges.
Isomap, LLE and the eigenmaps hold dense n × n tables and solve a dense symmetric eigenproblem: O(n²) memory, O(n³)
time in the worst case (about a second at 1,000 patients)."""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import curve_fit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial.distance import pdist
from scipy.stats import chi2, rankdata

from . import spectral as _sp

__all__ = ["perplexity_search", "tsne_affinities", "tsne_kl", "tsne_gradient", "tsne", "tsne_place",
           "umap_widths", "umap_graph", "umap_ab", "umap", "umap_place", "neighbour_preservation", "group_spread",
           "geodesic_distances", "classical_mds", "mds_place", "isomap", "isomap_place", "lle_weights", "lle",
           "lle_place", "laplacian_eigenmaps", "eigenmaps_place", "shepard", "alignment_matrix",
           "rp_matrix", "rp_transform", "jl_min_dim", "rp_ratio_law", "rp_within", "squared_distance_ratios",
           "neighbour_overlap", "spread_gain"]

SEED = 42
EPS = np.finfo(float).eps


def _sq(A, B=None) -> np.ndarray:
    """Squared Euclidean distances between the rows of A and of B (A itself when B is None), floored at 0."""
    A = np.asarray(A, float)
    B = A if B is None else np.asarray(B, float)
    D = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.maximum(D, 0.0)


def perplexity_search(D2, perplexity: float, tol: float = 1e-5, max_iter: int = 200) -> dict:
    """Each row's Gaussian neighbourhood with the given perplexity → dict(P, beta, sigma, perplexity). D2 holds squared
    distances from each patient (row) to each candidate neighbour (column); np.inf marks a column that is not a
    candidate (a patient's own column). Each row of P sums to 1.

    🗣️ Plain: each patient spreads 100% of their attention over the other patients, most on the closest, fading with
    distance like a bell curve. *Perplexity* is how many neighbours that attention is spread over, in effect: at
    perplexity 3 it is as if the patient attended equally to 3 others. A patient in a crowded part of the data gets a
    narrow bell, one in a sparse part a wide one, so everybody ends up with the same effective number of neighbours.
    💻 Developer: per row, bisection on β = 1/(2σ²) (doubling or halving until bracketed, then midpoints), all rows at
    once: p_j ∝ exp(−β(d²_j − min d²)); stop when |H − log perplexity| < tol for every row. O(max_iter·n·m) time,
    O(n·m) memory. Matches scikit-learn's _binary_search_perplexity.
    🔬 Technical: p_(j|i) = exp(−β_i d²_ij) / Σ_(k≠i) exp(−β_i d²_ik); β_i solves H(P_i) = log Perp, with Shannon entropy
    H in nats, so Perp = e^H = 2^(H in bits) (van der Maaten and Hinton 2008). H falls monotonically in β, so the root
    is unique when the row's distances are not all equal; the shift by min d² leaves P_i and H unchanged and stops
    exp underflowing.

    Hand-derived: one patient, candidates at squared distances [0, 0, 1]: at β = ln 2 the weights are 1, 1, ½, so
    P = [0.4, 0.4, 0.2] and the perplexity is exp(H) = 2.871746. Asking for perplexity 2.871746 returns β = ln 2 =
    0.693147, σ = 1/√(2β) = 0.849322.
    """
    D2 = np.atleast_2d(np.asarray(D2, float))
    D = D2 - np.min(D2, axis=1, keepdims=True)
    target = np.log(perplexity)
    beta, lo, hi = np.ones(len(D)), np.full(len(D), -np.inf), np.full(len(D), np.inf)
    Dz = np.where(np.isfinite(D), D, 0.0)
    for _ in range(max_iter + 1):
        W = np.exp(-D * beta[:, None])
        S = W.sum(1)
        P = W / S[:, None]
        H = np.log(S) + beta * (Dz * P).sum(1)
        diff = H - target
        live = np.abs(diff) >= tol             # rows still searching; converged rows keep their β
        if not live.any() or _ == max_iter:
            break
        up = live & (diff > 0)                 # entropy too high: neighbourhood too wide, raise β
        dn = live & (diff <= 0)
        lo = np.where(up, beta, lo)
        hi = np.where(dn, beta, hi)
        beta = np.where(up, np.where(np.isinf(hi), beta * 2, (beta + hi) / 2), np.where(dn, np.where(np.isinf(lo), beta / 2, (beta + lo) / 2), beta))
    return {"P": P, "beta": beta, "sigma": 1 / np.sqrt(2 * beta), "perplexity": np.exp(H)}


def tsne_affinities(X, perplexity: float = 30.0) -> dict:
    """t-SNE's joint affinities → dict(P (n × n, symmetric, sums to 1, zero diagonal), P_cond, sigma).

    🗣️ Plain: each pair of patients gets one number, how strongly they belong together: the average of the attention
    each pays the other (perplexity_search), shared out so that all the numbers add up to 1. Two patients who are each
    other's close neighbours get a large number; two far apart get almost nothing.
    💻 Developer: D2 = squared distances with inf on the diagonal; P_cond = perplexity_search(D2, perplexity)['P'];
    P = (P_cond + P_condᵀ) / (2n), floored at machine epsilon off the diagonal as scikit-learn does. O(n²·p) time for
    the distances, O(n²) memory.
    🔬 Technical: p_ij = (p_(j|i) + p_(i|j)) / 2n, so Σ_j p_ij > 1/(2n) for every i: even an outlying patient keeps a
    share of the cost (van der Maaten and Hinton 2008, the "symmetric SNE" step).

    Hand-derived: three patients at x = 0, 1, 3 with perplexity 1.5 give p(0,1) the largest joint affinity of the three
    pairs and p(0,3) the smallest; every row of P_cond sums to 1 and P sums to 1. (The test also checks P against
    scikit-learn's _joint_probabilities on random data.)
    """
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    D2 = _sq(X)
    np.fill_diagonal(D2, np.inf)
    s = perplexity_search(D2, perplexity)
    n = len(X)
    P = (s["P"] + s["P"].T) / (2 * n)
    P = np.maximum(P, EPS)
    np.fill_diagonal(P, 0.0)
    return {"P": P, "P_cond": s["P"], "sigma": s["sigma"]}


def _q(Y):
    W = 1.0 / (1.0 + _sq(Y))
    np.fill_diagonal(W, 0.0)
    return W, W.sum()


def tsne_kl(P, Y) -> float:
    """t-SNE's cost: the Kullback–Leibler divergence KL(P ‖ Q) between the affinities P and the map's Q.

    🗣️ Plain: a score for how badly the map tells the truth about who belongs with whom: 0 when the map's pairings
    match the data's exactly, larger the more strongly-linked pairs the map pulls apart. Pairs the data says are
    linked but the map puts far apart cost most; pairs the map puts close that the data does not link cost little.
    💻 Developer: W = 1/(1 + ‖yᵢ − yⱼ‖²) with zero diagonal; Q = W / ΣW; Σ P log(P / Q) over P > 0. O(n²) time and
    memory.
    🔬 Technical: C = Σ_(i≠j) p_ij log(p_ij / q_ij), q_ij = (1 + ‖yᵢ − yⱼ‖²)⁻¹ / Σ_(k≠l)(1 + ‖y_k − y_l‖²)⁻¹, the
    Student-t (one degree of freedom, Cauchy) kernel; C ≥ 0 with equality iff Q = P (Gibbs).

    Hand-derived: two patients, P = [[0, ½], [½, 0]]: any map gives Q = P, so KL = 0. Three patients with P uniform
    (⅙ off the diagonal) at y = 0, 1, 2: weights ½, ½, ⅕ for the pairs (0,1), (1,2), (0,2), so Q = 5/24, 5/24, 1/12
    and KL = ⅓ log(4/5) + ⅓ log(4/5) + ⅓ log 2 = 0.082287.
    """
    P = np.asarray(P, float)
    W, Z = _q(np.asarray(Y, float).reshape(len(P), -1))
    m = P > 0
    return float(np.sum(P[m] * np.log(P[m] / (W[m] / Z))))


def tsne_gradient(P, Y, exaggeration: float = 1.0) -> np.ndarray:
    """The gradient of t-SNE's cost with respect to every map position (n × d), with P multiplied by exaggeration.

    🗣️ Plain: for each patient on the map, the direction and strength of the push they feel: pulled towards the
    patients the data links them to more than the map does, pushed away from those the map puts closer than the data
    does. Early in the fit the pulls are multiplied (exaggeration) so that linked patients gather into groups first.
    💻 Developer: W = 1/(1 + D²) (zero diagonal), Q = W / ΣW, M = (αP − Q) ⊙ W; grad = 4(diag(M·1) − M) Y. O(n²·d)
    time, O(n²) memory.
    🔬 Technical: ∂C/∂yᵢ = 4 Σ_j (p_ij − q_ij)(yᵢ − yⱼ)(1 + ‖yᵢ − yⱼ‖²)⁻¹ (van der Maaten and Hinton 2008, eq. 5),
    an attraction along P and a repulsion along Q; with αP in place of P the attraction is α times stronger.

    Hand-derived: two patients, P = [[0, ½], [½, 0]], at y = 0 and 1: Q = P, so the gradient is 0. With exaggeration
    2: M = (1 − ½)·½ = ¼, so ∂C/∂y₀ = 4 · ¼ · (0 − 1) = −1 and ∂C/∂y₁ = +1.
    """
    P = np.asarray(P, float)
    Y = np.asarray(Y, float).reshape(len(P), -1)
    W, Z = _q(Y)
    M = (exaggeration * P - W / Z) * W
    return 4.0 * (M.sum(1)[:, None] * Y - M @ Y)


def _pca_init(X, d=2, scale=1e-4):
    Xc = np.asarray(X, float) - np.mean(X, 0)
    U, s, _ = np.linalg.svd(Xc, full_matrices=False)
    k = min(d, U.shape[1])
    Y = np.zeros((len(Xc), d))
    Y[:, :k] = U[:, :k] * s[:k]
    sg = np.sign(Y[np.abs(Y).argmax(0), np.arange(d)])
    Y = Y * np.where(sg == 0, 1.0, sg)                  # each axis turned so its largest score is positive
    return Y / np.std(Y[:, 0]) * scale


def tsne(X, perplexity: float = 30.0, n_iter: int = 1000, exaggeration: float = 12.0, exaggeration_iter: int = 250,
         learning_rate: float | None = None, init="pca", seed: int = SEED, d: int = 2, P=None, record_every: int = 50) -> dict:
    """Exact t-SNE → dict(Y, kl, trace (iteration, KL) pairs, P, sigma, learning_rate).

    🗣️ Plain: lay the patients out on a sheet so that patients who are close neighbours in the data end up close on the
    sheet. Each patient's neighbours are found with their own width (perplexity_search); then the dots are moved, a
    little at a time, along the push each feels (tsne_gradient), until the sheet's pairings match the data's as well as
    they can. The sheet keeps who is next to whom; it does not keep how far apart groups are or how spread out each is.
    💻 Developer: P = tsne_affinities(X, perplexity); Y₀ = the first d principal-component scores scaled to SD 10⁻⁴
    (init='pca'), N(0, 10⁻⁴) (init='random') or an array; then n_iter steps of gradient descent with momentum (0.5 for
    the first exaggeration_iter steps, 0.8 after), per-coordinate gains (+0.2 when the gradient changes sign, × 0.8
    otherwise, floor 0.01) and P × exaggeration for the first exaggeration_iter steps. learning_rate None = max(n / (4 ×
    exaggeration), 50) (Belkina et al. 2019, scikit-learn's 'auto'). O(n_iter·n²) time, O(n²) memory; 1,000 patients ×
    1,000 steps take seconds to tens of seconds.
    🔬 Technical: minimises C(Y) = KL(P ‖ Q) (tsne_kl) over Y ∈ ℝ^(n×d); C is non-convex, so the result depends on Y₀
    and the schedule; the heavy-tailed Student-t q lets moderately distant pairs sit far apart, which removes SNE's
    crowding but also means that map distances between groups, and a group's area, are not distances or spreads in
    the data (van der Maaten and Hinton 2008; Wattenberg et al. 2016). Early exaggeration with α·η/n near 1 behaves as
    a spectral embedding of P (Linderman and Steinerberger 2019; Arora et al. 2018). PCA initialisation keeps more of
    the large-scale layout than a random one (Kobak and Berens 2019).

    Hand-derived: two patients always end with Q = P (two points have one pairwise distance, and q normalises it to
    ½ = p), so the final KL is 0 whatever the start. Four patients, a tight pair at (0, 0), (0, 0.1) and another at
    (10, 0), (10, 0.1), with perplexity 1.5 and learning rate 0.3, finish with each pair closer on the map than either
    is to the other pair. (At learning rate 1 rounding decides whether they do, and at 50, the floor of the default,
    four patients overshoot: the default is built for hundreds.)
    """
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    n = len(X)
    aff = tsne_affinities(X, perplexity) if P is None else {"P": np.asarray(P, float), "sigma": None}
    P = aff["P"]
    g = np.random.default_rng(seed)
    if isinstance(init, str):
        Y = _pca_init(X, d) if init == "pca" else g.normal(0, 1e-4, (n, d))
    else:
        Y = np.array(init, float).reshape(n, d)
    eta = max(n / (4 * exaggeration), 50.0) if learning_rate is None else float(learning_rate)
    upd, gains, trace = np.zeros_like(Y), np.ones_like(Y), []
    for it in range(n_iter):
        early = it < exaggeration_iter
        grad = tsne_gradient(P, Y, exaggeration if early else 1.0)
        flip = upd * grad < 0                  # the step and the gradient disagree: speed up that coordinate
        gains = np.maximum(np.where(flip, gains + 0.2, gains * 0.8), 0.01)
        upd = (0.5 if early else 0.8) * upd - eta * gains * grad
        Y = Y + upd
        if (it + 1) % record_every == 0 or it == n_iter - 1:
            trace.append((it + 1, tsne_kl(P, Y)))
    return {"Y": Y, "kl": trace[-1][1], "trace": trace, "P": P, "sigma": aff["sigma"], "learning_rate": eta}


def tsne_place(X_ref, Y_ref, X_new, perplexity: float = 30.0, n_iter: int = 300, learning_rate: float = 1.0,
               momentum: float = 0.8) -> np.ndarray:
    """New patients placed on a finished t-SNE map, the map held still → their positions (m × d).

    🗣️ Plain: t-SNE draws its map once, for the patients it was given; it has no built-in way to add a new one. This
    rule finds the new patient's neighbours among the mapped patients (with the same perplexity), starts the new dot at
    the attention-weighted average of their places, then nudges only the new dot until its pairings on the map match
    its pairings in the data as well as they can. The old dots never move.
    💻 Developer: P = perplexity_search(D²(X_new, X_ref), perplexity)['P'] (rows sum to 1); Y = P @ Y_ref; then
    n_iter steps of gradient descent with momentum and gains on each new patient's own cost. New patients do not
    interact. O(n_iter·m·n·d) time, O(m·n) memory.
    🔬 Technical: for each new x, y* = argmin_y KL(p(·|x) ‖ q(·|y)), p(j|x) as in perplexity_search over the n
    reference patients and q(j|y) = wⱼ / Σ_k w_k with wⱼ = (1 + ‖y − yⱼ‖²)⁻¹; ∇_y = 2 Σⱼ (p(j|x) − q(j|y)) wⱼ (y − yⱼ).
    The reference map is fixed, so the joint objective t-SNE optimised is not revisited (in the spirit of openTSNE's
    transform; Poličar et al. 2019). Non-convex in y, so the start at the weighted mean matters.

    Hand-derived: reference patients at x = 0 and 2, mapped to −1 and +1; a new patient at x = 1 is equally far from
    both, so p = (½, ½), the start is 0 and, by symmetry, the gradient there is 0: it is placed at 0.
    """
    Xr, Xn = (np.asarray(A, float) for A in (X_ref, X_new))
    Xr, Xn = (A[:, None] if A.ndim == 1 else A for A in (Xr, Xn))
    Yr = np.asarray(Y_ref, float).reshape(len(Xr), -1)
    P = perplexity_search(_sq(Xn, Xr), perplexity)["P"]
    Y = P @ Yr
    upd, gains = np.zeros_like(Y), np.ones_like(Y)
    for _ in range(n_iter):
        Dy = Y[:, None, :] - Yr[None, :, :]
        W = 1.0 / (1.0 + (Dy ** 2).sum(-1))
        Q = W / W.sum(1, keepdims=True)
        grad = 2.0 * np.einsum("mn,mnd->md", (P - Q) * W, Dy)
        flip = upd * grad < 0                  # the step and the gradient disagree: speed up that coordinate
        gains = np.maximum(np.where(flip, gains + 0.2, gains * 0.8), 0.01)
        upd = momentum * upd - learning_rate * gains * grad
        Y = Y + upd
    return Y


def umap_widths(dists, k: int | None = None, rho=None, n_iter: int = 64, tol: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """UMAP's per-patient offset ρ and width σ from the distances to their neighbours (nearest first, self excluded)
    → (rho, sigma). k defaults to the number of columns + 1 (the patient plus its neighbours, as UMAP counts).

    🗣️ Plain: UMAP takes each patient's nearest neighbour as fully connected, whatever the distance (ρ is that
    distance), then lets the links to the next neighbours fade beyond it. The fade's width σ is set so that every
    patient's links add up to the same total, log₂ k, so a patient in a sparse part of the data reaches as far, in
    neighbours, as one in a crowded part.
    💻 Developer: ρᵢ = the smallest non-zero distance (or the given rho); bisection on σᵢ so that Σⱼ exp(−max(0,
    dᵢⱼ − ρᵢ)/σᵢ) = log₂ k; σᵢ floored at 10⁻³ × the row's mean distance, as umap-learn does. O(n_iter·n·k) time.
    🔬 Technical: the membership of j in i's neighbourhood is μ(j|i) = exp(−max(0, dᵢⱼ − ρᵢ)/σᵢ) (McInnes et al. 2018,
    the local metric that makes each patient's neighbourhood uniform); the sum is increasing in σ, so the root is
    unique when the target lies between the count of neighbours at ρ and k − 1.

    Hand-derived: neighbour distances [1, 2, 3] with k = 4: ρ = 1 and log₂ 4 = 2, so 1 + e^(−1/σ) + e^(−2/σ) = 2,
    i.e. e^(−1/σ) = (√5 − 1)/2 = 0.618034, σ = 1/ln(1.618034) = 2.078087.
    """
    D = np.atleast_2d(np.asarray(dists, float))
    k = D.shape[1] + 1 if k is None else k
    if rho is None:
        rho = np.array([r[r > 0][0] if np.any(r > 0) else 0.0 for r in D])
    rho = np.broadcast_to(np.asarray(rho, float), (len(D),)).copy()
    target = np.log2(k)
    lo, hi, sig = np.zeros(len(D)), np.full(len(D), np.inf), np.ones(len(D))
    for _ in range(n_iter):
        s = np.exp(-np.maximum(D - rho[:, None], 0.0) / sig[:, None]).sum(1)
        live = np.abs(s - target) >= tol       # rows still searching
        if not live.any():
            break
        big = live & (s > target)              # too much membership: narrow the width
        small = live & (s <= target)
        hi = np.where(big, sig, hi)
        lo = np.where(small, sig, lo)
        sig = np.where(big, (lo + hi) / 2, np.where(small, np.where(np.isinf(hi), sig * 2, (lo + hi) / 2), sig))
    sig = np.maximum(sig, 1e-3 * D.mean(1))
    return rho, sig


def umap_graph(X, n_neighbors: int = 15) -> dict:
    """UMAP's fuzzy neighbour graph → dict(W (n × n, symmetric, in [0, 1], zero diagonal), idx, dist, rho, sigma).

    🗣️ Plain: link every patient to their n_neighbors − 1 nearest others, each link a strength between 0 and 1
    (umap_widths). The links are one-sided at first: A may count B as close while B, in a crowd, does not count A.
    The two sides are then joined as "either says so": the strength of a link is the chance that at least one of the
    two patients holds it, a + b − a·b.
    💻 Developer: distances, the n_neighbors − 1 nearest non-self neighbours per row (umap-learn counts the patient
    itself as the first of n_neighbors), (ρ, σ) = umap_widths, A[i, j] = exp(−max(0, d − ρᵢ)/σᵢ), W = A + Aᵀ − A ⊙ Aᵀ.
    O(n²·p) for the exact neighbour search (umap-learn approximates it), O(n²) memory here.
    🔬 Technical: each local fuzzy simplicial set (one per patient's metric) is combined by the probabilistic t-conorm,
    the fuzzy union (McInnes et al. 2018, section 3.1); a link's weight is the probability the 1-simplex exists.

    Hand-derived: X = [0, 1, 3, 6] with n_neighbors 3 (two neighbours each): patient 0's neighbours are at 1 and 3, ρ =
    1, and the target log₂ 3 = 1.584963 gives e^(−2/σ) = 0.584963, σ = 3.729899; so A[0, 1] = 1 and A[0, 2] = 0.584963.
    Patient 1 also holds 0 at full strength, so W[0, 1] = 1 + 1 − 1 = 1.
    """
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    D = np.sqrt(_sq(X))
    np.fill_diagonal(D, np.inf)
    m = n_neighbors - 1
    idx = np.argsort(D, axis=1, kind="stable")[:, :m]
    dist = np.take_along_axis(D, idx, 1)
    rho, sig = umap_widths(dist, k=n_neighbors)
    A = np.zeros_like(D)
    np.put_along_axis(A, idx, np.exp(-np.maximum(dist - rho[:, None], 0.0) / sig[:, None]), 1)
    W = A + A.T - A * A.T
    np.fill_diagonal(W, 0.0)
    return {"W": W, "idx": idx, "dist": dist, "rho": rho, "sigma": sig}


def umap_ab(min_dist: float = 0.1, spread: float = 1.0) -> tuple[float, float]:
    """The (a, b) of UMAP's map-side curve 1/(1 + a·d^(2b)), fitted to "1 up to min_dist, then exp(−(d − min_dist)/spread)".

    🗣️ Plain: on the map, UMAP needs a rule for how linked two dots look at a given distance. It wants dots closer than
    min_dist to count as fully linked and the link to fade beyond that; a and b set the smooth curve that comes closest
    to that wish. A smaller min_dist lets dots pack more tightly on the map.
    💻 Developer: scipy.optimize.curve_fit of 1/(1 + a·x^(2b)) to the target on x = linspace(0, 3·spread, 300), start
    (1, 1), as umap-learn's find_ab_params does. Microseconds.
    🔬 Technical: the curve is a smooth, differentiable stand-in for the step-then-exponential target, so the map's
    cross-entropy has a gradient everywhere; b = 1, a = 1 is t-SNE's Cauchy kernel up to normalisation.

    Hand-derived: min_dist 0.1, spread 1 gives a = 1.577 and b = 0.895, the values umap-learn uses by default
    (1.576943 and 0.895061).
    """
    x = np.linspace(0, spread * 3, 300)
    target = np.where(x < min_dist, 1.0, np.exp(-(x - min_dist) / spread))
    (a, b), _ = curve_fit(lambda x, a, b: 1.0 / (1.0 + a * x ** (2 * b)), x, target, p0=(1.0, 1.0))
    return float(a), float(b)


def _sgd(Y, Yt, head, tail, w, n_epochs, a, b, alpha0, neg_rate, g, move_other):
    """UMAP's epoch-sampled optimiser; the edges due in one epoch are applied together from that epoch's positions."""
    eps = w.max() / w
    eps_neg = eps / neg_rate
    nxt, nxt_neg = eps.copy(), eps_neg.copy()
    clip = lambda v: np.clip(v, -4.0, 4.0)
    for e in range(n_epochs):
        alpha = alpha0 * (1.0 - e / n_epochs)
        due = np.flatnonzero(nxt <= e)
        if len(due) == 0:
            continue
        i, j = head[due], tail[due]
        diff = Y[i] - Yt[j]
        d2 = (diff ** 2).sum(1)
        c = np.where(d2 > 0, -2 * a * b * np.power(np.maximum(d2, 1e-300), b - 1) / (1 + a * np.power(d2, b)), 0.0)
        step = clip(c[:, None] * diff) * alpha
        np.add.at(Y, i, step)
        if move_other:
            np.add.at(Yt, j, -step)
        nxt[due] += eps[due]
        n_neg = np.maximum((e - nxt_neg[due]) / eps_neg[due], 0).astype(int)
        nxt_neg[due] += n_neg * eps_neg[due]
        ii = np.repeat(i, n_neg)
        kk = g.integers(0, len(Yt), len(ii))
        diff = Y[ii] - Yt[kk]
        d2 = (diff ** 2).sum(1)
        c = np.where(d2 > 0, 2 * b / ((0.001 + d2) * (1 + a * np.power(d2, b))), 0.0)
        np.add.at(Y, ii, clip(c[:, None] * diff) * alpha)
    return Y


def umap(X, n_neighbors: int = 15, min_dist: float = 0.1, n_epochs: int = 500, init="spectral", seed: int = SEED,
         negative_sample_rate: int = 5, learning_rate: float = 1.0, d: int = 2) -> dict:
    """UMAP → dict(Y, graph (umap_graph's dict), a, b, init, components).

    🗣️ Plain: build the neighbour links (umap_graph), lay the patients out roughly from the links' overall pattern,
    then repeatedly pick a link, pull its two dots together, and push the first dot away from a few patients picked at
    random. Strong links are picked more often. The pulls keep neighbours together; the random pushes keep everyone
    else from piling up. Like t-SNE, the result keeps who is next to whom, not how far apart groups are.
    💻 Developer: G = umap_graph(X, n_neighbors); (a, b) = umap_ab(min_dist); Y₀ = the 2nd and 3rd eigenvectors of
    the graph's symmetric normalised Laplacian (init='spectral'; PCA if the graph is in pieces), 'pca', 'random' or an
    array, scaled to [0, 10]; each directed edge is sampled once every max(w)/w epochs (edges below max(w)/n_epochs
    are dropped); attraction −2ab·d^(2(b−1))/(1 + a·d^(2b)) and negative_sample_rate repulsions 2b/((0.001 + d²)(1 +
    a·d^(2b))) per sample, each coordinate step clipped to ±4, step size learning_rate·(1 − epoch/n_epochs). The edges
    due in one epoch are applied together (umap-learn applies them one by one). O(n_epochs·n·k·neg) time.
    🔬 Technical: stochastic gradient descent on the fuzzy-set cross-entropy Σ w_ij log(w_ij/v_ij) + (1 − w_ij)
    log((1 − w_ij)/(1 − v_ij)), v_ij = 1/(1 + a‖yᵢ − yⱼ‖^(2b)), with the repulsive term estimated by negative sampling
    (McInnes et al. 2018). Negative sampling changes the objective actually minimised (Böhm et al. 2022; Damrich and
    Hamprecht 2021), so UMAP is not the minimiser of the cross-entropy as written. Non-convex; depends on Y₀ and seed.

    Hand-derived: two pairs far apart, x = 0, 0.1 and 10, 10.1, with n_neighbors 2: each patient's one neighbour is its
    partner (ρ = 0.1, membership 1), so the graph is two separate links of weight 1, and the map puts each pair closer
    together than either is to the other pair.
    """
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    n, g = len(X), np.random.default_rng(seed)
    G = umap_graph(X, n_neighbors)
    a, b = umap_ab(min_dist)
    W = G["W"].copy()
    W[W < W.max() / n_epochs] = 0.0
    comps = connected_components(W > 0, directed=False)[0]
    how = init if isinstance(init, str) else "array"
    if how == "spectral" and comps == 1:
        dg = W.sum(1)
        L = np.eye(n) - W / np.sqrt(np.outer(dg, dg))
        Y = eigh(L, subset_by_index=[1, d])[1]
    elif how in ("spectral", "pca"):
        Y, how = _pca_init(X, d, 1.0), "pca"
    elif how == "random":
        Y = g.uniform(-10, 10, (n, d))
    else:
        Y = np.array(init, float).reshape(n, d)
    Y = Y + g.normal(0, 1e-4 * np.abs(Y).max(), Y.shape)
    Y = 10 * (Y - Y.min(0)) / (Y.max(0) - Y.min(0))
    head, tail = np.nonzero(W)
    Y = _sgd(Y, Y, head, tail, W[head, tail], n_epochs, a, b, learning_rate, negative_sample_rate, g, True)
    return {"Y": Y, "graph": G, "a": a, "b": b, "init": how, "components": int(comps)}


def umap_place(X_ref, Y_ref, X_new, n_neighbors: int = 15, min_dist: float = 0.1, n_epochs: int = 100, seed: int = SEED,
               negative_sample_rate: int = 5, learning_rate: float = 0.25) -> np.ndarray:
    """New patients placed on a finished UMAP map, the map held still, as umap-learn's transform does → positions (m × d).

    🗣️ Plain: find the new patient's nearest mapped patients, give each link a strength (closer, stronger), start the
    new dot at the strength-weighted average of their places, then run UMAP's pulls and random pushes on the new dot
    only. The old dots never move.
    💻 Developer: the n_neighbors nearest reference patients per new patient; ρ = 0 and σ from neighbours 2 … n_neighbors
    (umap_widths, as umap-learn's transform calibrates), memberships exp(−d/σ) for all n_neighbors; Y₀ = the
    row-normalised memberships @ Y_ref; then _sgd with the reference fixed (move_other False), n_epochs, step size
    learning_rate (umap-learn: a quarter of the fit's). O(m·n·p + n_epochs·m·k·neg) time.
    🔬 Technical: minimises the same sampled cross-entropy as umap() over the new rows of Y only, with the reference
    rows as constants, so the new patients do not interact with each other; the map is not refitted.

    Hand-derived: reference patients at x = 0 and 2, mapped to 0 and 10, n_neighbors 2: a new patient at x = 1 is
    equally far from both, so the weights are equal and the start (n_epochs = 0 returns it) is 5.
    """
    Xr, Xn = (np.asarray(A, float) for A in (X_ref, X_new))
    Xr, Xn = (A[:, None] if A.ndim == 1 else A for A in (Xr, Xn))
    Yr = np.asarray(Y_ref, float).reshape(len(Xr), -1)
    D = np.sqrt(_sq(Xn, Xr))
    idx = np.argsort(D, axis=1, kind="stable")[:, :n_neighbors]
    dist = np.take_along_axis(D, idx, 1)
    _, sig = umap_widths(dist[:, 1:], k=n_neighbors, rho=0.0) if n_neighbors > 1 else (None, np.ones(len(Xn)))
    w = np.exp(-dist / sig[:, None])
    Y = ((w / w.sum(1, keepdims=True))[:, :, None] * Yr[idx]).sum(1)
    if n_epochs <= 0:
        return Y
    wf = w.ravel()
    keep = wf >= wf.max() / n_epochs
    head, tail = np.repeat(np.arange(len(Xn)), n_neighbors)[keep], idx.ravel()[keep]
    a, b = umap_ab(min_dist)
    return _sgd(Y.copy(), Yr.copy(), head, tail, wf[keep], n_epochs, a, b, learning_rate, negative_sample_rate,
                np.random.default_rng(seed), False)


def neighbour_preservation(X, Y, k: int = 15) -> np.ndarray:
    """Per patient, the share of their k nearest neighbours in the data that are also among their k nearest on the map.

    🗣️ Plain: for each patient, list the k others most like them in the data, and the k others closest to them on the
    map; the score is how much the two lists overlap. 1 means the map kept every neighbour; a random sheet would keep
    about k/(n − 1).
    💻 Developer: idx_X = knn of X (self excluded), idx_Y = knn of Y; |idx_X ∩ idx_Y| / k per row. O(n²·(p + d)) time,
    O(n²) memory.
    🔬 Technical: the k-ary neighbourhood preservation (Lee and Verleysen 2009; "kNN recall"), a purely local measure:
    it is blind to how groups are placed relative to one another and to their spreads.

    Hand-derived: X = [0, 1, 2, 10] and map Y = [0, 1, 10, 2] with k = 1: nearest in X are 1, 0 (tie with 2 resolved
    to the lower index, 1 → 0), 1, 2; on the map 1, 0, 3, 1; kept 1, 1, 0, 0.
    """
    def knn(Z):
        Z = np.asarray(Z, float)
        D = _sq(Z[:, None] if Z.ndim == 1 else Z)
        np.fill_diagonal(D, np.inf)
        return np.argsort(D, axis=1, kind="stable")[:, :k]
    a, b = knn(X), knn(Y)
    return np.array([len(np.intersect1d(r, s)) / k for r, s in zip(a, b)])


def group_spread(Z, groups) -> dict:
    """Each group's spread: the root-mean-square distance of its patients from the group's own centre → {group: value}.

    🗣️ Plain: how widely a group's patients are scattered, in the same units as the distances: the typical distance of
    a member from the group's average member. Comparing two groups' spreads in the data and on the map shows whether
    the map kept which group is the more varied.
    💻 Developer: for each label g, sqrt(mean over i in g of ‖zᵢ − z̄_g‖²). O(n·p).
    🔬 Technical: s_g = (tr Σ_g)^½, Σ_g the group's covariance with divisor n_g; the ratio s₁/s₀ is invariant to
    rotating or uniformly rescaling Z, so it can be compared between the data and a map.

    Hand-derived: Z = [[0, 0], [2, 0], [0, 0], [0, 4]], groups [a, a, b, b]: group a has centre (1, 0) and spread 1;
    group b centre (0, 2) and spread 2.
    """
    Z = np.asarray(Z, float)
    Z = Z[:, None] if Z.ndim == 1 else Z
    groups = np.asarray(groups)
    return {gr: float(np.sqrt(((Z[groups == gr] - Z[groups == gr].mean(0)) ** 2).sum(1).mean())) for gr in np.unique(groups)}


# ── geodesic distances, MDS, Isomap, LLE, Laplacian eigenmaps ─────────────────────────────────────────────────────────
def _knn(A, Q=None, k: int = 10):
    """The k nearest rows of A to each row of Q (A itself, self excluded, when Q is None), nearest first, ties broken
    by row order → (idx, dist), each len(Q) × k."""
    A = np.asarray(A, float)
    A = A[:, None] if A.ndim == 1 else A
    D = np.sqrt(_sq(A if Q is None else (np.asarray(Q, float)[:, None] if np.ndim(Q) == 1 else Q), A))
    if Q is None:
        np.fill_diagonal(D, np.inf)
    idx = np.argsort(D, axis=1, kind="stable")[:, :k]
    return idx, np.take_along_axis(D, idx, 1)


def geodesic_distances(X, k: int) -> dict:
    """Distances along a neighbour graph → dict(G (n × n shortest-path lengths; inf between pieces), W (n × n edge
    lengths, 0 where there is no edge), components). Patients i and j share an edge when either is among the other's k
    nearest; the edge's length is their straight-line distance.

    🗣️ Plain: on a rolled-up sheet, the straight line between two patients can cut across the gap between two turns of
    the roll. A *geodesic* distance instead walks from patient to patient, each step only to one of the k patients
    nearest to where you stand, and adds up the steps: like measuring a coastline by walking it rather than flying.
    If every step stays on the sheet, the walk follows the sheet; one step across the gap (a *short-cut*) and every
    walk that can use it is cut short.
    💻 Developer: idx, d = k nearest (self excluded); W[i, idx[i]] = d; W = max(W, Wᵀ); G =
    scipy.sparse.csgraph.shortest_path(W, method="D", directed=False) (Dijkstra from every patient). O(n²·p) for the
    distances, O(n·(n·k + n) log n) for the paths; O(n²) memory.
    🔬 Technical: G is the shortest-path metric of the symmetric k-NN graph with Euclidean edge weights. For points
    sampled densely enough from a smooth manifold, with k small enough that no edge leaves the manifold, G converges to
    the manifold's geodesic distance (Bernstein, de Silva, Langford and Tenenbaum 2000); a single edge between two
    sheets that are far apart along the manifold breaks this for every pair whose shortest path uses it.

    Hand-derived: the L-shaped five points (0, 2), (0, 1), (0, 0), (1, 0), (2, 0) with k = 2: the edges are the four
    unit steps plus (0, 2)–(0, 0) and (0, 0)–(2, 0), both of length 2; end to end the walk is 4, the straight line
    2√2 = 2.828427; one piece.
    """
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    n = len(X)
    idx, d = _knn(X, None, k)
    W = np.zeros((n, n))
    W[np.arange(n)[:, None], idx] = d
    W = np.maximum(W, W.T)
    g = csr_matrix(W)
    return {"G": shortest_path(g, method="D", directed=False), "W": W,
            "components": int(connected_components(g, directed=False)[0])}


def classical_mds(D, d: int = 2) -> dict:
    """Classical (Torgerson) multidimensional scaling of a distance table → dict(Y (n × d coordinates), values (all n
    eigenvalues of the double-centred table, largest first), V (n × d eigenvectors), mu (each column's mean squared
    distance, kept for mds_place)).

    🗣️ Plain: MDS is given only a table of distances between patients (no measurements at all) and draws a map whose
    straight-line distances match the table as closely as it can. If the table came from points on a flat sheet, the
    map is that sheet, turned or flipped; if it came from straight lines through a curled sheet, the map faithfully
    draws those misleading straight lines.
    💻 Developer: B = −½ J D² J with J = I − 11ᵀ/n; values, V = eigh(B) sorted largest first; Y = V[:, :d]·√values[:d].
    O(n³) time for the full spectrum, O(n²) memory.
    🔬 Technical: if D is Euclidean, B = XXᵀ for the centred configuration X, so Y recovers X up to rotation and
    reflection and minimises the strain ‖B − YYᵀ‖_F over rank-d Y (Torgerson 1952; Gower 1966; Eckart–Young). On a
    non-Euclidean table (geodesic or graph distances) B has negative eigenvalues, which the d-column map drops. With
    Euclidean input distances, classical MDS equals PCA's scores.

    Hand-derived: three patients at 0, 1 and 3 on a line: the table [[0, 1, 3], [1, 0, 2], [3, 2, 0]] gives the top
    eigenvalue 42/9 = 4.666667 (the sum of squared centred positions) and the 1-D map ±(−4/3, −1/3, 5/3); the other two
    eigenvalues are 0.
    """
    D2 = np.asarray(D, float) ** 2
    n = len(D2)
    J = np.eye(n) - 1.0 / n
    B = -0.5 * J @ D2 @ J
    vals, V = eigh((B + B.T) / 2)
    vals, V = vals[::-1], V[:, ::-1]
    V = V[:, :d] * np.where(V[np.abs(V[:, :d]).argmax(0), np.arange(d)] < 0, -1.0, 1.0)   # sign: largest entry positive
    return {"Y": V * np.sqrt(np.maximum(vals[:d], 0.0)), "values": vals, "V": V, "mu": D2.mean(0)}


def mds_place(fit: dict, D_new) -> np.ndarray:
    """New patients placed on a finished classical-MDS map from their distances to the fitted patients alone (m × n
    table) → their coordinates (m × d). The map does not move.

    🗣️ Plain: a new patient brings only a list of how far they are from each patient already on the map. The rule
    finds the spot whose distances to the map's patients best match that list, the way a navigator fixes a position
    from distances to known landmarks.
    💻 Developer: y = −½ (D_new² − mu) V / √values[:d], row by row. O(m·n·d) time.
    🔬 Technical: Gower's (1968) add-a-point formula, the landmark-MDS triangulation of de Silva and Tenenbaum (2004):
    y = −½ Λ^(−1/2) Vᵀ(δ − δ̄), δ the new squared distances, δ̄ the column means of the fitted D². Applied to a fitted
    patient's own column it returns that patient's coordinates exactly (Vᵀ1 = 0 for every eigenvalue ≠ 0); a new
    patient is projected onto the map's d axes, so whatever lies off them is lost.

    Hand-derived: patients at 0, 1, 2, 3 and 4 on a line, mapped in 1-D (±(−2, −1, 0, 1, 2), top eigenvalue 10); a
    new patient at distances 5, 4, 3, 2, 1 lands at ±3, the same sign as the patient at 4.
    """
    d = fit["V"].shape[1]
    return -0.5 * ((np.atleast_2d(np.asarray(D_new, float)) ** 2 - fit["mu"][None, :]) @ fit["V"]) / np.sqrt(fit["values"][:d])[None, :]


def isomap(X, k: int, d: int = 2) -> dict:
    """Isomap → the classical_mds dict of the geodesic table plus G, W and components (geodesic_distances). Raises
    ValueError when the neighbour graph falls into more than one piece.

    🗣️ Plain: walk the sheet (geodesic distances), then hand MDS the table of walking distances. If the walks stayed
    on the sheet, MDS lays the sheet out flat, unrolled, with each patient where they belong along it.
    💻 Developer: g = geodesic_distances(X, k); f = classical_mds(g['G'], d); f.update(g). O(n³) time, O(n²) memory.
    🔬 Technical: Tenenbaum, de Silva and Langford (2000). On an isometrically flat manifold (the Swiss roll is one)
    with no short-cut edges, the geodesic table is nearly Euclidean and the map recovers the flat coordinates up to a
    rigid motion; a short-cut edge makes the table non-Euclidean and can fold the map. The neighbourhood size k trades
    a disconnected graph (k too small) against short-cuts (k too large).

    Hand-derived: the L-shaped five points of geodesic_distances with k = 2 and d = 1: the walking distances are those
    of five points 1 apart on a line, so the map is ±(−2, −1, 0, 1, 2) with top eigenvalue 10.
    """
    g = geodesic_distances(X, k)
    if g["components"] > 1:
        raise ValueError(f"the {k}-nearest-neighbour graph has {g['components']} pieces: raise k")
    f = classical_mds(g["G"], d)
    f.update(g)
    return f


def isomap_place(X_ref, fit: dict, X_new, k: int) -> np.ndarray:
    """New patients placed on a finished Isomap map (m × d): their geodesic distance to each fitted patient is the
    shortest walk through one of their k nearest fitted patients, then mds_place. The map does not move.

    🗣️ Plain: a new patient steps onto the sheet at their k nearest past patients and walks on from there; the walking
    distances fix their place on the unrolled map.
    💻 Developer: idx, d = k nearest fitted rows; G_new[i, j] = min_m (d[i, m] + G[idx[i, m], j]); mds_place(fit,
    G_new). O(m·k·n) time and memory.
    🔬 Technical: the out-of-sample extension of Isomap through the landmark-MDS formula (de Silva and Tenenbaum 2004;
    Bengio et al. 2004). A new patient whose nearest fitted patients sit on the wrong turn of the roll inherits their
    walks.

    Hand-derived: the L-shaped five points mapped in 1-D with k = 2; a new patient at (3, 0) with k = 1 steps on at
    (2, 0), walks 5, 4, 3, 2, 1 to the five, and lands at ±3, on the side of (2, 0).
    """
    Xr = np.asarray(X_ref, float)
    Xr = Xr[:, None] if Xr.ndim == 1 else Xr
    Xn = np.asarray(X_new, float).reshape(-1, Xr.shape[1])
    idx, dist = _knn(Xr, Xn, k)
    G_new = (dist[:, :, None] + fit["G"][idx]).min(1)
    return mds_place(fit, G_new)


def lle_weights(X_ref, X_query, k: int, reg: float = 1e-3, loo: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Each query patient's reconstruction weights on their k nearest reference patients → (idx, weights), each
    m × k; every row of weights sums to 1. loo=True asks it of the reference patients themselves, self excluded.

    🗣️ Plain: describe a patient as a mix of their k nearest neighbours, "60% like this one, 30% like that one, 10%
    like the third", choosing the shares so that the mix lands as close as possible to the patient. The shares add
    up to 100% and can be negative. When there are more neighbours than measurements, many mixes land exactly on the
    patient; the *regulariser* reg picks a tame one, and a large reg pushes every share towards 1/k.
    💻 Developer: Z = X_ref[idx[i]] − x_i; C = ZZᵀ + reg·tr(ZZᵀ)·I (reg alone if the trace is 0); solve C w = 1;
    w /= Σw. Batched over queries: O(m·(k²·p + k³)) time, O(m·k²) memory. scikit-learn's barycenter_weights.
    🔬 Technical: w minimises ‖x_i − Σ_j w_j x_j‖² subject to Σ_j w_j = 1 (Roweis and Saul 2000), plus the ridge
    term reg·tr(C)·‖w‖²; the constrained minimiser is C⁻¹1 / 1ᵀC⁻¹1. The weights are unchanged by rotating, rescaling
    or shifting the neighbourhood. C has rank at most p, so for k > p it is singular without the ridge; as reg → ∞, w →
    1/k.

    Hand-derived: a patient at 1 with neighbours at 0 and 3 (1-D, k = 2): C = [[1, −2], [−2, 4]] is singular; as reg
    → 0 the weights tend to (2/3, 1/3), which rebuild the patient exactly (0·2/3 + 3·1/3 = 1). A patient at 0 between
    −1 and 1 gets (½, ½) for every reg > 0.
    """
    Xr = np.asarray(X_ref, float)
    Xr = Xr[:, None] if Xr.ndim == 1 else Xr
    Xq = np.asarray(X_query, float).reshape(-1, Xr.shape[1])
    idx, _ = _knn(Xr, None, k) if loo else _knn(Xr, Xq, k)
    Z = Xr[idx] - Xq[:, None, :]
    C = Z @ Z.transpose(0, 2, 1)
    tr = np.trace(C, axis1=1, axis2=2)
    C = C + np.where(tr > 0, reg * tr, reg)[:, None, None] * np.eye(k)[None]
    w = np.linalg.solve(C, np.ones((len(Xq), k, 1)))[:, :, 0]
    return idx, w / w.sum(1, keepdims=True)


def lle(X, k: int, d: int = 2, reg: float = 1e-3) -> dict:
    """Locally linear embedding → dict(Y (n × d), values (the bottom d + 1 eigenvalues of M, the first ≈ 0), W (n × n
    reconstruction weights), idx).

    🗣️ Plain: first write every patient as a mix of their k nearest neighbours (lle_weights). Then draw a flat map on
    which every patient is, as nearly as possible, the same mix of the same neighbours. Only those local recipes are
    kept: distances between patients far apart play no part.
    💻 Developer: idx, w = lle_weights(X, X, k, reg, loo=True); W[i, idx[i]] = w[i]; M = (I − W)ᵀ(I − W); vals, V =
    eigh(M, subset_by_index=[0, d]); Y = V[:, 1:]. O(n·k³ + n³) time, O(n²) memory.
    🔬 Technical: Roweis and Saul (2000): min_Y Σ_i ‖y_i − Σ_j W_ij y_j‖² = tr(YᵀMY) subject to YᵀY = I and Σ_i y_i = 0;
    the minimiser is the eigenvectors of M for its 2nd to (d + 1)th smallest eigenvalues (the smallest is 0, with
    the constant vector, because each row of W sums to 1). The constraint YᵀY = I fixes the scale, so map distances are
    in no unit; nothing stops the map from collapsing onto a curve when the weights are poorly conditioned.

    Hand-derived: five patients at 0, 1, 2, 3, 4 with k = 2, d = 1 and a tiny reg: the ends rebuild themselves from the
    next two (weights 2 and −1), the middle three from their two sides (½, ½); every patient is rebuilt exactly, so the
    smallest eigenvalue is 0 and the map is a straight-line function of position (|correlation| 1), order kept.
    """
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    n = len(X)
    idx, w = lle_weights(X, X, k, reg, loo=True)
    W = np.zeros((n, n))
    W[np.arange(n)[:, None], idx] = w
    IW = np.eye(n) - W
    vals, V = eigh(IW.T @ IW, subset_by_index=[0, d])
    Y = V[:, 1:d + 1] * np.where(V[np.abs(V[:, 1:d + 1]).argmax(0), np.arange(1, d + 1)] < 0, -1.0, 1.0)
    return {"Y": Y, "values": vals, "W": W, "idx": idx}


def lle_place(X_ref, Y_ref, X_new, k: int, reg: float = 1e-3) -> np.ndarray:
    """New patients placed on a finished LLE map (m × d): the same mix of the same k nearest fitted patients' map
    positions as of their measurements. The map does not move.

    🗣️ Plain: rebuild the new patient from their k nearest past patients (lle_weights), then put them on the map at
    the same mix of those patients' map positions.
    💻 Developer: idx, w = lle_weights(X_ref, X_new, k, reg); y = Σ_j w_j Y_ref[idx_j]. O(m·(n·p + k³)) time.
    🔬 Technical: Saul and Roweis's (2003) out-of-sample rule; it is exact for a fitted patient only when that
    patient's map position is itself the mix of its neighbours' (zero embedding cost). With weights that sum to 1 but
    may be negative, a new patient can land outside its neighbours' hull.

    Hand-derived: fitted patients at 0 and 3 mapped to 0 and 10; a new patient at 1 with k = 2 and a tiny reg gets
    weights (2/3, 1/3) and lands at 10/3 = 3.333333.
    """
    idx, w = lle_weights(X_ref, X_new, k, reg)
    Yr = np.asarray(Y_ref, float)
    Yr = Yr.reshape(len(Yr), -1)
    return (w[:, :, None] * Yr[idx]).sum(1)


def laplacian_eigenmaps(X, k: int, sigma: float | None = None, d: int = 2) -> dict:
    """Laplacian eigenmaps (spectral embedding) on the symmetric k-nearest-neighbour graph → dict(Y (n × d), values
    (the d eigenvalues after the zero one), W, degree, k, sigma). Edge weights are 1 (sigma None) or the heat kernel
    exp(−d²/(2σ²)).

    🗣️ Plain: link each patient to their k nearest, each link with a strength (all equal, or fading with distance).
    Then give every patient a number so that strongly linked patients get nearly the same number, without everyone
    getting the same one. The best such number, then the next best, are the patient's two map coordinates. Like
    beads on elastic, the map keeps who is next to whom, not how far apart they are.
    💻 Developer: W from the kNN edges (1, or exp(−d²/2σ²)); E = spectral.spectral_embedding(W, d + 1, 'random_walk');
    Y = E['U'][:, 1:]. O(n²·p + n³) time, O(n²) memory. Matches scikit-learn's spectral_embedding on the same W.
    🔬 Technical: Belkin and Niyogi (2003): min Σ_ij w_ij ‖y_i − y_j‖² = 2 tr(YᵀLY) subject to YᵀDY = I, YᵀD1 = 0,
    solved by the generalised eigenproblem L u = λ D u (L = D − W), dropping the constant solution at λ = 0. On a
    long thin sheet (here about 89 by 21) the low eigenvectors are cosines along the long side, and the first one
    that varies across the short side comes much later, so a two-column map can hold the long side twice and the short
    side not at all.

    Hand-derived: four patients at 0, 1, 3 and 6 with k = 1 and weights 1 form the path 0–1–3–6 (degrees 1, 2, 2, 1);
    the first non-zero eigenvalue is 0.5 and the coordinate is ∝ (1, 0.5, −0.5, −1): the order is kept, the gaps of 1,
    2 and 3 become equal steps.
    """
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    n = len(X)
    idx, dist = _knn(X, None, k)
    W = np.zeros((n, n))
    W[np.arange(n)[:, None], idx] = 1.0 if sigma is None else np.exp(-dist ** 2 / (2.0 * sigma ** 2))
    W = np.maximum(W, W.T)
    E = _sp.spectral_embedding(W, d + 1, "random_walk")
    U = E["U"][:, 1:d + 1]
    U = U * np.where(U[np.abs(U).argmax(0), np.arange(d)] < 0, -1.0, 1.0)
    return {"Y": U, "values": E["values"][1:d + 1], "W": W, "degree": W.sum(1), "k": k, "sigma": sigma}


def eigenmaps_place(X_ref, fit: dict, X_new) -> np.ndarray:
    """New patients placed on a finished Laplacian-eigenmaps map by the Nyström rule (m × d): their weighted average
    of their k nearest fitted patients' coordinates, each coordinate divided by (1 − its eigenvalue). The map does not
    move.

    🗣️ Plain: link the new patient to their k nearest past patients with the same kind of links, then put them at the
    link-weighted average of those patients' map positions, nudged slightly outwards (the nudge is tiny when the
    eigenvalue is near 0, as here).
    💻 Developer: idx, d = k nearest fitted; w = 1 or exp(−d²/2σ²); y = (w @ Y[idx]) / (Σw · (1 − λ)). O(m·n·p).
    🔬 Technical: the Nyström extension of the random-walk eigenvectors, u_i = Σ_j w_ij u_j / (d_i (1 − λ)) read as an
    interpolation formula (Bengio et al. 2004); applied to a fitted patient with its own weights it returns its own
    coordinates. Only the new patient's own k links are used, not the edges that would point back at them.

    Hand-derived: the path 0–1–3–6 of laplacian_eigenmaps (eigenvalue 0.5); a new patient whose one nearest is the
    patient at 0 lands at 0's coordinate divided by 1 − 0.5, twice as far out.
    """
    Xr = np.asarray(X_ref, float)
    Xr = Xr[:, None] if Xr.ndim == 1 else Xr
    Xn = np.asarray(X_new, float).reshape(-1, Xr.shape[1])
    idx, dist = _knn(Xr, Xn, fit["k"])
    w = np.ones_like(dist) if fit["sigma"] is None else np.exp(-dist ** 2 / (2.0 * fit["sigma"] ** 2))
    return (w[:, :, None] * fit["Y"][idx]).sum(1) / (w.sum(1)[:, None] * (1.0 - fit["values"][None, :]))


def shepard(D_ref, D_map) -> dict:
    """A Shepard read-out of a map against a reference distance table (both n × n, same patients) → dict(stress
    (Kruskal's stress-1 after the best single scale factor), scale (that factor), rank (Spearman correlation of the
    pairwise distances)).

    🗣️ Plain: a *Shepard diagram* plots, for every pair of patients, their distance on the map against their
    distance in the reference (the truth, or what the method was given). A perfect map puts every pair on one straight
    line. *Stress* is how far the pairs sit off the best straight line through the origin, as a share: 0 is perfect,
    1 is no agreement. *Rank* asks only whether closer pairs stay closer (1 is perfect order).
    💻 Developer: a, b = upper triangles of D_ref, D_map; scale = a·b / b·b; stress = sqrt(Σ(a − scale·b)² / Σa²) =
    sqrt(1 − (a·b)² / (a·a · b·b)); rank = Pearson correlation of the ranks of a and b. O(n² log n) time, O(n²) memory.
    🔬 Technical: stress-1 (Kruskal 1964) with the map rescaled by least squares, so maps in different units (LLE and
    eigenmaps have none) can be compared; it equals the sine of the angle between the two distance vectors. Rank is
    the non-metric view: it ignores any monotone bending of distance.

    Hand-derived: reference distances (1, 2, 3) and map distances (2, 4, 6): stress 0, scale 0.5, rank 1. Map (1, 3, 2):
    a·b = 13, a·a = b·b = 14, stress = sqrt(1 − 169/196) = 0.371154, scale 13/14 = 0.928571, rank 0.5.
    """
    Dr, Dm = np.asarray(D_ref, float), np.asarray(D_map, float)
    iu = np.triu_indices(len(Dr), 1)
    a, b = Dr[iu], Dm[iu]
    ab, aa, bb = a @ b, a @ a, b @ b
    return {"stress": float(np.sqrt(max(0.0, 1.0 - ab ** 2 / (aa * bb)))), "scale": float(ab / bb),
            "rank": float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])}


def alignment_matrix(Zs, k: int = 10) -> np.ndarray:
    """Mutual k-nearest-neighbour alignment between every pair of representations of the same patients (Huh et al.
    2024) → m × m table, 1 on the diagonal: entry (a, b) is the mean share of each patient's k nearest neighbours under
    representation a that are also among their k nearest under b.

    🗣️ Plain: give two maps of the same patients. For each patient, list their 10 nearest neighbours on each map and
    count how many names are on both lists; the alignment is that overlap, as a share, averaged over patients. 1
    means the two maps agree on everyone's neighbours; two unrelated maps share about k/(n − 1).
    💻 Developer: idx_a = kNN of each Z (self excluded); A[a, b] = mean_i |idx_a[i] ∩ idx_b[i]| / k. O(m·n²·p) for the
    neighbour lists, O(m²·n·k²) for the overlaps; O(n²) memory at a time.
    🔬 Technical: Huh et al.'s m_NN (their Appendix A), the mean neighbourhood intersection normalised by k;
    symmetric, local (only the k nearest count), not ordinal, and blind to how far apart distant patients are. It
    equals neighbour_preservation(Z_a, Z_b, k).mean().

    Hand-derived: Z₁ = (0, 1, 2, 10) and Z₂ = (0, 1, 10, 2) with k = 1: nearest under Z₁ are 1, 0, 1, 2 and under Z₂
    1, 0, 3, 1; two of four agree, so the off-diagonal entry is 0.5.
    """
    idx = [_knn(Z, None, k)[0] for Z in Zs]
    m = len(idx)
    A = np.eye(m)
    for a in range(m):
        for b in range(a + 1, m):
            A[a, b] = A[b, a] = (idx[a][:, :, None] == idx[b][:, None, :]).any(2).sum(1).mean() / k
    return A


# ── random projections (08.03.04) ───────────────────────────────────────────────────────────────────────────────────
def rp_matrix(p: int, k: int, kind: str = "gaussian", s: float = 3.0, seed: int = SEED) -> np.ndarray:
    """A random projection matrix, k × p, scaled so that on average it keeps every squared distance: E‖Rx‖² = ‖x‖².

    🗣️ Plain: to squeeze a record of p measurements into k numbers, make each new number a random mix of the old ones:
    add some measurements and take away others, each with a random weight, the same weights for every patient. Nothing
    about the patients is used to choose the weights. Averaged over many such mixes, the distance between two patients
    comes out as it was; any one mix stretches some distances and shrinks others.
    💻 Developer: kind="gaussian": RandomState(seed).normal(0, 1/√k, (k, p)), entry for entry scikit-learn's
    GaussianRandomProjection(k, random_state=seed).components_. kind="sparse" (Achlioptas 2003; Li, Hastie and Church
    2006 for large s): each entry √(s/k)·(+1 with probability 1/(2s), 0 with 1 − 1/s, −1 with 1/(2s)), from one
    RandomState(seed).uniform draw; s = 3 leaves two thirds of the entries 0, s = √p is "very sparse". O(k·p) time and
    memory; no patient data needed.
    🔬 Technical: entries i.i.d. with mean 0 and variance 1/k, so E RᵀR = I_p and E‖Rx‖² = ‖x‖² for every x. Gaussian:
    k‖Rx‖²/‖x‖² ~ χ²_k exactly for every x ≠ 0 (rotation invariance), so Var(‖Rx‖²/‖x‖²) = 2/k. Sparse, with fourth
    moment s per scaled entry and q = Σxᵢ⁴/‖x‖⁴: Var = (2 + (s − 3)q)/k, so s = 3 matches the Gaussian's 2/k and s > 3
    adds variance for x concentrated on a few coordinates.

    Hand-derived: kind="sparse", s = 3, k = 2: every entry is 0 or ±√(3/2) = ±1.224745. kind="gaussian", p = 4, k = 1,
    seed = 0: RandomState(0).normal(0, 1, 4) = [1.764052, 0.400157, 0.978738, 2.240893].
    """
    rng = np.random.RandomState(seed)
    if kind == "gaussian":
        return rng.normal(0.0, 1.0 / np.sqrt(k), (k, p))
    if kind == "sparse":
        u = rng.uniform(size=(k, p))
        return np.sqrt(s / k) * ((u < 1 / (2 * s)).astype(float) - (u > 1 - 1 / (2 * s)).astype(float))
    raise ValueError(f"kind must be 'gaussian' or 'sparse', not {kind!r}")


def rp_transform(X, R) -> np.ndarray:
    """Each patient's k new numbers under a projection matrix R (k × p): Z = X Rᵀ.

    🗣️ Plain: apply the same mix to every patient's record; each patient now has k numbers in place of p.
    💻 Developer: np.asarray(X) @ R.T; O(n·p·k) time, O(n·k) memory. R from rp_matrix, or any k × p matrix. No
    centring: a linear map treats the difference between two patients the same wherever the origin sits.
    🔬 Technical: z = Rx is linear, so zᵢ − zⱼ = R(xᵢ − xⱼ): any statement about R applied to one vector holds for
    the difference between a pair of patients.

    Hand-derived: X = [[1, 2, 3]], R = [[1, 0, −1], [0, 1, 0]] → [[−2, 2]].
    """
    X = np.asarray(X, float)
    return (X[:, None] if X.ndim == 1 else X) @ np.atleast_2d(np.asarray(R, float)).T


def jl_min_dim(n, eps):
    """The Johnson–Lindenstrauss bound: k = ⌈4 ln n / (ε²/2 − ε³/3)⌉ random dimensions are enough for every pair of n
    patients to keep its squared distance within a factor 1 ± ε.

    🗣️ Plain: how many numbers per patient a random mix needs before it is safe to promise that no pair among n
    patients has its squared distance stretched or shrunk by more than a share ε. The answer grows with the number of
    patients (slowly, with its logarithm), grows steeply as ε shrinks, and does not depend on how many measurements
    the record holds.
    💻 Developer: np.ceil(4·log(n) / (ε²/2 − ε³/3)) as int, vectorised over n and ε; ε in (0, 1). scikit-learn's
    johnson_lindenstrauss_min_dim truncates instead of rounding up, so it is one lower whenever the bound is not whole.
    🔬 Technical: Dasgupta and Gupta (2003): for k ≥ 4(ε²/2 − ε³/3)⁻¹ ln n and R with i.i.d. N(0, 1/k) entries, each
    pair breaks (1 − ε)‖u − v‖² ≤ ‖Ru − Rv‖² ≤ (1 + ε)‖u − v‖² with probability at most 2/n², so all n(n − 1)/2
    pairs hold together with probability at least 1/n. The bound is sufficient, not necessary. ε²/2 − ε³/3 rises to
    1/6 at ε = 1, so below k = 24 ln n the bound promises no ε under 1.

    Hand-derived: n = 4, ε = 0.5: 4 ln 4 / (1/8 − 1/24) = 48 ln 4 = 66.54 → 67; n = 1000, ε = 0.5: 48 ln 1000 = 331.57 →
    332.
    """
    n, eps = np.asarray(n, float), np.asarray(eps, float)
    if np.any(eps <= 0) or np.any(eps >= 1) or np.any(n < 1):
        raise ValueError("jl_min_dim needs 0 < eps < 1 and n ≥ 1")
    k = np.ceil(4 * np.log(n) / (eps ** 2 / 2 - eps ** 3 / 3)).astype(np.int64)
    return int(k) if k.ndim == 0 else k


def rp_ratio_law(k: int):
    """The exact law of a pair's squared-distance ratio under a Gaussian random projection to k dimensions:
    ‖Ru − Rv‖² / ‖u − v‖² ~ χ²_k / k, the same for every pair → a frozen scipy distribution.

    🗣️ Plain: under a Gaussian random mix, how much a pair's squared distance is stretched or shrunk is pure chance,
    and the odds are the same for every pair of patients, whoever they are: they depend on k alone. This gives those
    odds: the chance of any stretch, its middle value and its spread.
    💻 Developer: scipy.stats.chi2(k, scale=1/k): .cdf, .ppf, .pdf; .mean() = 1, .var() = 2/k. O(1).
    🔬 Technical: for fixed x ≠ 0 and R with i.i.d. N(0, 1/k) entries, Rx ~ N(0, (‖x‖²/k)·I_k), so k‖Rx‖²/‖x‖² ~ χ²_k.
    This is each pair's law over draws of R; under one R the ratios of different pairs are dependent, so a share of
    pairs from one R scatters around its expectation.

    Hand-derived: k = 1: P(ratio ≤ 4) = P(|Z| ≤ 2) = 0.954500; k = 2: median 2 ln 2 / 2 = ln 2 = 0.693147.
    """
    return chi2(k, scale=1.0 / k)


def rp_within(k, eps):
    """The share of pairs a Gaussian random projection to k dimensions is expected to keep within 1 ± ε of their
    squared distance: P(1 − ε ≤ χ²_k/k ≤ 1 + ε).

    🗣️ Plain: before drawing any mix, the share of patient pairs whose squared distance will come out no more than a
    share ε away from the truth, on average over mixes. It depends on k and ε only, not on the patients.
    💻 Developer: F(k(1 + ε)) − F(k(1 − ε)) with F the χ²_k distribution function; vectorised over k and ε; O(1).
    🔬 Technical: by linearity of expectation this is the expected share over any fixed set of pairs, however their
    ratios depend on one another. The Chernoff bound behind Dasgupta and Gupta (2003) gives
    ≥ 1 − 2·exp(−k(ε²/2 − ε³/3)/2).

    Hand-derived: k = 1, ε = 1: P(χ²₁ ≤ 2) = P(|Z| ≤ √2) = erf(1) = 0.842701.
    """
    k, eps = np.asarray(k, float), np.asarray(eps, float)
    out = chi2.cdf(k * (1 + eps), k) - chi2.cdf(np.maximum(k * (1 - eps), 0.0), k)
    return float(out) if np.ndim(out) == 0 else out


def squared_distance_ratios(X, Z) -> np.ndarray:
    """Every pair's squared distance after a map divided by before: ‖zᵢ − zⱼ‖² / ‖xᵢ − xⱼ‖² for i < j.

    🗣️ Plain: for each pair of patients, how far apart they are after the squeeze compared with before, on the squared
    scale: 1 kept exactly, 0.5 halved, 2 doubled.
    💻 Developer: pdist(Z, 'sqeuclidean') / pdist(X, 'sqeuclidean') in pdist's order (0, 1), (0, 2), …, (n − 2, n − 1);
    a pair at distance 0 in X gives nan. O(n²·(p + k)) time, O(n²) memory (n(n − 1)/2 values: 499,500 at n = 1,000).
    🔬 Technical: ρᵢⱼ = ‖f(xᵢ) − f(xⱼ)‖² / ‖xᵢ − xⱼ‖²; f is an ε-embedding of the set exactly when every ρᵢⱼ lies in
    [1 − ε, 1 + ε]. An orthogonal projection onto any k axes (PCA's included) gives ρᵢⱼ ≤ 1 for every pair.

    Hand-derived: X = [[0, 0], [3, 4], [6, 8]], Z = [[0], [3], [6]]: squared distances 25, 100, 25 become 9, 36, 9;
    every ratio 0.36.
    """
    X, Z = (np.asarray(A, float) for A in (X, Z))
    X, Z = (A[:, None] if A.ndim == 1 else A for A in (X, Z))
    a, b = pdist(X, "sqeuclidean"), pdist(Z, "sqeuclidean")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a > 0, b / np.where(a > 0, a, 1.0), np.nan)


def neighbour_overlap(idx_a, idx_b) -> np.ndarray:
    """Per patient, the share of the neighbours on list a that also appear on list b (lists of equal length m).

    🗣️ Plain: two lookups each named the m past patients most like this new patient; the score is how many names are
    on both lists, as a share of m. 1: the same patients, in whatever order; 0: none in common.
    💻 Developer: (idx_a[:, :, None] == idx_b[:, None, :]).any(2).mean(1); O(n·m²) time. Rows are query patients,
    entries reference indices with no repeats within a row (as classification.knn_neighbours returns them).
    🔬 Technical: |N_a(x) ∩ N_b(x)| / m, the recall at m of lookup b against lookup a; between a query set and a
    reference set it is the neighbourhood preservation of Lee and Verleysen (2009).

    Hand-derived: a = [[1, 2], [3, 4]], b = [[2, 5], [6, 7]] → [0.5, 0].
    """
    a, b = np.atleast_2d(np.asarray(idx_a)), np.atleast_2d(np.asarray(idx_b))
    return (a[:, :, None] == b[:, None, :]).any(2).mean(1)


def spread_gain(S, R) -> float:
    """The factor by which a linear map multiplies the total spread of a covariance: tr(R S Rᵀ) / tr(S).

    🗣️ Plain: the patients' spread (or the spread between groups' averages) is stretched or shrunk by a squeeze; this
    is by how much, as a multiple: 1 kept, 0.5 halved. Comparing the multiple for the spread between groups with the
    one for the spread inside them says whether the squeeze pushed the groups apart or together.
    💻 Developer: np.trace(R @ S @ R.T) / np.trace(S); O(k·p²). R is k × p, any matrix.
    🔬 Technical: tr(RSRᵀ)/tr(S) = E‖R(x − x̄)‖² / E‖x − x̄‖² for x with covariance S; for R with i.i.d. entries of
    variance 1/k its expectation over R is 1 for every S. With S = B and S = W from decomposition.between_within,
    gain(B)/gain(W) is the factor by which the map multiplies the groups' separation tr B / tr W.

    Hand-derived: S = diag(3, 1): R = [[1, 0]] → 0.75; R = [[2, 0]] → 3; R = [[0, 1], [1, 0]] → 1.
    """
    S, R = np.asarray(S, float), np.atleast_2d(np.asarray(R, float))
    return float(np.trace(R @ S @ R.T) / np.trace(S))
