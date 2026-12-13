"""shared.methods.manifold — t-SNE and UMAP from scratch (module 08, Dimensionality Reduction, 03 Manifold Learning):
the perplexity search that gives each patient its own neighbourhood width, t-SNE's joint affinities, its cost and
gradient, the optimiser (early exaggeration, momentum, per-coordinate gains), and a rule that places new patients on a
finished map without moving it; UMAP's per-patient distance offsets and widths, its fuzzy neighbour graph, the curve
behind min_dist, the epoch-sampled optimiser with negative sampling, and its own placement rule for new patients; two
read-outs of a finished map, the share of each patient's nearest neighbours the map kept and each group's spread.

Distances are Euclidean on whatever columns are passed (here, a patch's 256 brightness values): nothing here rescales.
t-SNE holds n × n tables, O(n²) memory (8·n² bytes, 8 MB at 1,000 patients) and O(n²) time per iteration (exact, no
Barnes–Hut tree). UMAP holds an n × n distance table once, to find the neighbours, then works on the ~n·k edges."""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import curve_fit
from scipy.sparse.csgraph import connected_components

__all__ = ["perplexity_search", "tsne_affinities", "tsne_kl", "tsne_gradient", "tsne", "tsne_place",
           "umap_widths", "umap_graph", "umap_ab", "umap", "umap_place", "neighbour_preservation", "group_spread"]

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
    (10, 0), (10, 0.1), with perplexity 1.5 and learning rate 1, finish with each pair closer on the map than either
    is to the other pair. (At learning rate 50, the floor of the default, four patients overshoot: the default is
    built for hundreds.)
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
