"""shared.methods.fewshot — metric-based meta-learning (module 25, Meta-Learning, 25.01.01): Siamese, prototypical,
matching and relation networks from scratch in NumPy, their losses with hand-written gradients, episode sampling, and
the size, shape and site measurements that define and read lesion types.

A network (the encoder) turns each image patch into a short list of numbers, its embedding z. It is trained on many
small tasks (episodes) drawn from common lesion types: each episode shows one or a few examples (the support) of N
types and asks which type each of some further patches (the queries) is. At test time the same is asked of rare types
the network never saw, with no further training: the answer comes from comparing embeddings. The four methods differ
in what is compared and how: Siamese, pairs by distance; prototypical, a query with each type's mean embedding;
matching, a query with every support example, weighted by similarity; relation, a query with each type through a
second small network that learns the comparison itself.

Conventions. Patches (n, H, W) are flattened, centred on the training patches' per-pixel mean and divided by their
overall standard deviation (stored as 'mean' and 'scale'). Layers are autoencoders' [W, b] lists, tanh between layers
and linear at the end: encoder pixels → hidden → dim; the relation module 2·dim → rel_hidden → 1, then a sigmoid.
Episode labels are 0..N−1 within the episode; an episode is (support rows, support labels, query rows, query labels).
Optimiser: autoencoders.adam_step.
"""
from __future__ import annotations

import numpy as np

from .autoencoders import _backward, _forward, _layers, adam_step

__all__ = ["shape_measures", "sample_episode", "make_episodes", "distance_matrix", "class_prototypes",
           "prototype_loss", "matching_loss", "contrastive_pair_loss", "relation_loss", "fewshot_fit",
           "fewshot_encode", "fewshot_scores", "episode_accuracy"]

SEED = 42
DISTANCES = ("euclidean", "sqeuclidean", "cosine", "manhattan")


def shape_measures(B) -> np.ndarray:
    """Size, shape and site of the marked pixels in each binary image: area, elongation, and centre (column, row).

    🗣️ Plain: what a reader measures on a lesion outline: how many pixels it covers, whether it is wider than tall
    (elongation above 0), taller than wide (below 0) or round (near 0), and where its middle sits.
    💻 Developer: B (n, H, W) of 0/1. area = Σ B; cx, cy = the mean column and row of marked pixels; var_x, var_y =
    their variances, each plus 1/12 (a pixel is a unit square, not a point); elongation = ½·ln(var_x/var_y). Returns
    (n, 4) [area, elongation, cx, cy]; an image with no marked pixel gives area 0 and NaN for the rest. O(n·H·W).
    🔬 Technical: second moments of a filled ellipse with semi-axes a (along x) and b give var_x = a²/4, var_y = b²/4,
    so elongation = ln(a/b); load_imaging's lesion has a = r·e and b = r/e, so elongation = 2 ln e, whatever r.

    Hand-derived: one 1 × 3 horizontal bar of pixels at row 2, columns 1–3: area 3, cx 2, cy 2, var_x = 2/3 + 1/12 =
    0.75, var_y = 1/12, elongation ½·ln 9 = 1.098612.
    """
    B = np.asarray(B, float)
    H, W = B.shape[1:]
    yy, xx = np.mgrid[0:H, 0:W]
    a = B.sum((1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        cx, cy = (B * xx).sum((1, 2)) / a, (B * yy).sum((1, 2)) / a
        vx = (B * (xx - cx[:, None, None]) ** 2).sum((1, 2)) / a + 1 / 12
        vy = (B * (yy - cy[:, None, None]) ** 2).sum((1, 2)) / a + 1 / 12
        el = 0.5 * np.log(vx / vy)
    return np.column_stack([a, el, cx, cy])


def sample_episode(labels, classes, n_way: int, k_shot: int, n_query: int, rng, support_from=None,
                   query_from=None) -> tuple:
    """One N-way K-shot episode: N types drawn from `classes`, K support and Q query rows of each, no row twice.

    🗣️ Plain: a practice quiz. Pick N lesion types; show one (or K) confirmed example of each; then ask about Q more
    patches of each type which type they are.
    💻 Developer: types = rng.choice(classes, N, replace=False); for type j, K + Q rows drawn without replacement from
    rows with labels == type; the first K are support, the rest query. Returns (s_rows (N·K,), s_lab (N·K,) in 0..N−1,
    q_rows (N·Q,), q_lab (N·Q,), types (N,)). support_from / query_from (boolean, one per row): when given, support
    rows are drawn only where support_from is True and query rows only where query_from is True (the two pools
    should not overlap). O(n) per episode for the row lookup.
    🔬 Technical: the episodic protocol of Vinyals et al. (2016): training episodes mimic the test condition, so
    the loss is the expected few-shot error over the task distribution.

    Hand-derived: labels [0, 0, 1, 1, 2, 2], classes [0, 1, 2], N 3, K 1, Q 1: every row appears once, s_lab =
    q_lab = [0, 1, 2], and each support row shares its type with the query row of the same position.
    """
    labels = np.asarray(labels)
    types = rng.choice(np.asarray(classes), n_way, replace=False)
    s, q = [], []
    for t in types:
        if support_from is None and query_from is None:
            rows = rng.choice(np.flatnonzero(labels == t), k_shot + n_query, replace=False)
            s.append(rows[:k_shot])
            q.append(rows[k_shot:])
        else:
            s.append(rng.choice(np.flatnonzero((labels == t) & np.asarray(support_from)), k_shot, replace=False))
            q.append(rng.choice(np.flatnonzero((labels == t) & np.asarray(query_from)), n_query, replace=False))
    return (np.concatenate(s), np.repeat(np.arange(n_way), k_shot), np.concatenate(q),
            np.repeat(np.arange(n_way), n_query), types)


def make_episodes(labels, classes, n_way: int, k_shot: int, n_query: int, n: int, seed: int = SEED, support_from=None,
                  query_from=None) -> list:
    """n episodes from one generator, default_rng(seed), so every model can be scored on the same ones.

    🗣️ Plain: print one set of practice quizzes and give every method the same set.
    💻 Developer: [sample_episode(labels, classes, N, K, Q, rng, support_from, query_from) for _ in range(n)].
    O(n·rows).
    🔬 Technical: common random numbers: differences between models scored on the same episodes have lower variance
    than differences across independent episodes.

    Hand-derived: the same seed gives the same episodes twice; n = 4 gives 4 episodes.
    """
    rng = np.random.default_rng(seed)
    return [sample_episode(labels, classes, n_way, k_shot, n_query, rng, support_from, query_from) for _ in range(n)]


def distance_matrix(Q, S, kind: str = "euclidean") -> np.ndarray:
    """Distance from every row of Q to every row of S.

    🗣️ Plain: how far apart two lists of numbers are. Euclidean: the straight-line distance. Squared Euclidean: that
    distance times itself. Manhattan: the sum of the differences, as if walking a city's blocks. Cosine: 1 minus how
    closely the two lists point the same way, ignoring their lengths (0 for the same direction, 2 for opposite).
    💻 Developer: (nq, ns). sqeuclidean = ‖q‖² + ‖s‖² − 2 q·s (floored at 0); euclidean its square root; manhattan
    Σ|q − s|; cosine 1 − q·s/(‖q‖‖s‖). O(nq·ns·d) time, O(nq·ns) memory (manhattan O(nq·ns·d) memory).
    🔬 Technical: the squared Euclidean distance is a Bregman divergence, so the class mean minimises the summed
    distance to a class's points (Snell et al. 2017, §2.7); cosine is not, and is blind to the embedding's length.

    Hand-derived: Q = [[0, 0]], S = [[3, 4], [1, 0]]: euclidean [5, 1], sqeuclidean [25, 1], manhattan [7, 1]; with
    Q = [[1, 0]], cosine to [[3, 4], [0, 2]] is [1 − 0.6, 1 − 0] = [0.4, 1].
    """
    Q, S = np.atleast_2d(np.asarray(Q, float)), np.atleast_2d(np.asarray(S, float))
    if kind in ("euclidean", "sqeuclidean"):
        D = np.maximum((Q ** 2).sum(1)[:, None] + (S ** 2).sum(1)[None, :] - 2 * Q @ S.T, 0)
        return D if kind == "sqeuclidean" else np.sqrt(D)
    if kind == "manhattan":
        return np.abs(Q[:, None, :] - S[None, :, :]).sum(2)
    if kind == "cosine":
        return 1 - (Q / np.linalg.norm(Q, axis=1, keepdims=True)) @ (S / np.linalg.norm(S, axis=1, keepdims=True)).T
    raise ValueError(f"kind must be one of {DISTANCES}")


def class_prototypes(Z, y, n_way: int, reduce: str = "mean") -> np.ndarray:
    """One summary embedding per type: the mean (prototypical networks) or sum (relation networks) of its support rows.

    🗣️ Plain: for each type, the average of its examples' numbers: a single 'typical' example built from those seen.
    With one example per type, the prototype is that example.
    💻 Developer: C[k] = mean (or sum) of Z[y == k]; (N, d). O(n·d).
    🔬 Technical: c_k = |S_k|⁻¹ Σ_{(x, y) ∈ S_k} f(x) (Snell et al. 2017, eq. 1); Sung et al. (2018) sum K-shot
    embeddings instead.

    Hand-derived: Z = [[0, 0], [2, 2], [5, 1]], y = [0, 0, 1]: mean [[1, 1], [5, 1]], sum [[2, 2], [5, 1]].
    """
    Z, y = np.asarray(Z, float), np.asarray(y)
    Y = (y[:, None] == np.arange(n_way)[None, :]).astype(float)
    C = Y.T @ Z
    return C / Y.sum(0)[:, None] if reduce == "mean" else C


def _softmax(S):
    E = np.exp(S - S.max(1, keepdims=True))
    return E / E.sum(1, keepdims=True)


def _unit(Z):
    n = np.linalg.norm(Z, axis=1, keepdims=True)
    return Z / n, n


def _unit_back(U, n, dU):
    return (dU - U * np.sum(U * dU, 1, keepdims=True)) / n


def prototype_loss(Zq, yq, Zs, ys, n_way: int) -> dict:
    """Prototypical networks' episode loss, with its gradient: each query's softmax over minus its squared Euclidean
    distance to each type's mean support embedding.

    🗣️ Plain: average each type's examples into one typical point; a new patch is given a share of belief in each
    type that falls the further it sits from that type's point; the loss is how little belief went to the true type.
    💻 Developer: C = class_prototypes(Zs, ys); D = sqeuclidean(Zq, C); P = softmax(−D); loss = mean −log P[q, yq].
    dZq = 2(Zq·Σ_k G_qk − G C) and dC = −2(Gᵀ Zq − colsum(G)·C) with G = −(P − Y)/nq; dZs = dC[ys]/K. Returns
    {"loss", "dZq", "dZs", "P", "acc"}. O(nq·N·d).
    🔬 Technical: Snell et al. (2017) eqs 1–2 with d = squared Euclidean, which makes the classifier linear in z
    (§2.6): −‖z − c_k‖² = 2c_kᵀz − ‖c_k‖² + const.

    Hand-derived: Zq = [[0, 0]], yq = [0], Zs = [[0, 0], [1, 0]], ys = [0, 1]: D = [0, 1], P = [e/(e + 1), 1/(e + 1)] =
    [0.731059, 0.268941], loss = ln(1 + e⁻¹) = 0.313262.
    """
    Zq, Zs = np.asarray(Zq, float), np.asarray(Zs, float)
    yq, ys = np.asarray(yq), np.asarray(ys)
    Ys = (ys[:, None] == np.arange(n_way)[None, :]).astype(float)
    C = class_prototypes(Zs, ys, n_way)
    D = distance_matrix(Zq, C, "sqeuclidean")
    P = _softmax(-D)
    nq = len(Zq)
    loss = float(-np.log(P[np.arange(nq), yq]).mean())
    G = -(P - (yq[:, None] == np.arange(n_way)[None, :])) / nq     # dLoss/dD
    dZq = 2 * (Zq * G.sum(1, keepdims=True) - G @ C)
    dC = -2 * (G.T @ Zq - G.sum(0)[:, None] * C)
    dZs = (Ys / Ys.sum(0)) @ dC
    return {"loss": loss, "dZq": dZq, "dZs": dZs, "P": P, "acc": float(np.mean(P.argmax(1) == yq))}


def matching_loss(Zq, yq, Zs, ys, n_way: int, tau: float = 1.0) -> dict:
    """Matching networks' episode loss, with its gradient: each query attends to every support example by softmax of
    cosine similarity (divided by τ), and its belief in a type is the attention on that type's examples.

    🗣️ Plain: compare a new patch with every example shown, not with an average; each example gets a share of
    attention that grows with how alike the two are; the shares on each type's examples add up to the belief in that
    type.
    💻 Developer: S = cos(Zq, Zs)/τ; A = softmax_rows(S); P = A Y_s (N columns); loss = mean −log P[q, yq].
    dA = −Y_s[:, yq]ᵀ/(nq P[q, yq]); dS = A ⊙ (dA − Σ_i A_i dA_i); then back through the cosines. Returns {"loss",
    "dZq", "dZs", "P", "acc"}. O(nq·ns·d).
    🔬 Technical: Vinyals et al. (2016) eqs 1–2, a(x̂, x_i) = softmax(c(f(x̂), g(x_i))), with f = g the same encoder
    and no full-context embedding (the bidirectional LSTM over the support set is omitted); τ = 1 is the paper's
    plain cosine.

    Hand-derived: Zq = [[1, 0]], yq = [0], Zs = [[1, 0], [0, 1]], ys = [0, 1], τ 1: cosines [1, 0], P = [e/(e + 1),
    1/(e + 1)] = [0.731059, 0.268941], loss 0.313262.
    """
    Zq, Zs = np.asarray(Zq, float), np.asarray(Zs, float)
    yq, ys = np.asarray(yq), np.asarray(ys)
    Uq, nq_ = _unit(Zq)
    Us, ns_ = _unit(Zs)
    Ys = (ys[:, None] == np.arange(n_way)[None, :]).astype(float)
    A = _softmax(Uq @ Us.T / tau)
    P = A @ Ys
    nq = len(Zq)
    pt = P[np.arange(nq), yq]
    loss = float(-np.log(pt).mean())
    dA = -Ys[:, yq].T / (nq * pt[:, None])
    dS = A * (dA - (A * dA).sum(1, keepdims=True)) / tau
    dZq = _unit_back(Uq, nq_, dS @ Us)
    dZs = _unit_back(Us, ns_, dS.T @ Uq)
    return {"loss": loss, "dZq": dZq, "dZs": dZs, "P": P, "acc": float(np.mean(P.argmax(1) == yq))}


def contrastive_pair_loss(Za, Zb, same, margin: float = 1.0) -> dict:
    """The Siamese contrastive loss on pairs, with its gradient: pairs of one type are pulled together, pairs of two
    types pushed apart until they are at least `margin` away.

    🗣️ Plain: show the network two patches at a time and say only 'same type' or 'different types'. Same: the loss
    is how far apart their numbers sit. Different: the loss is how far short of a safe gap they fall; once that gap
    is reached, the pair costs nothing.
    💻 Developer: d = ‖za − zb‖; loss = mean[same·½d² + (1 − same)·½max(0, m − d)²]. Gradient wrt za: same → (za − zb);
    different with d < m → −(m − d)(za − zb)/d; else 0; dZb = −dZa; all divided by the number of pairs. Returns
    {"loss", "dZa", "dZb", "d"}. O(n·d).
    🔬 Technical: Hadsell, Chopra and LeCun (2006) eq. 4, the contrastive loss for a Siamese architecture (twin
    encoders with shared weights, Bromley et al. 1993). Koch, Zemel and Salakhutdinov (2015) instead learn a weighted
    L1 distance with a sigmoid and cross-entropy; that variant is not implemented here.

    Hand-derived: za = [[0, 0], [0, 0]], zb = [[3, 4], [0, 0.5]], same = [1, 0], m 1: d = [5, 0.5]; terms ½·25 = 12.5
    and ½·0.25 = 0.125; loss (12.5 + 0.125)/2 = 6.3125.
    """
    Za, Zb, same = np.asarray(Za, float), np.asarray(Zb, float), np.asarray(same, float)
    Df = Za - Zb
    d = np.sqrt((Df ** 2).sum(1)) + 1e-12
    gap = np.maximum(margin - d, 0)
    n = len(Za)
    loss = float((same * 0.5 * d ** 2 + (1 - same) * 0.5 * gap ** 2).mean())
    coef = same - (1 - same) * gap / d
    dZa = coef[:, None] * Df / n
    return {"loss": loss, "dZa": dZa, "dZb": -dZa, "d": d}


def relation_loss(rel, Zq, yq, Zs, ys, n_way: int) -> dict:
    """Relation networks' episode loss, with its gradient: a small second network scores each (type, query) pair
    from their two embeddings side by side, and the score is pushed to 1 for the true type and 0 for the others.

    🗣️ Plain: instead of a fixed ruler, a second small network is taught to judge 'how alike' from the two lists of
    numbers; it is trained to say 1 for the right type and 0 for the rest.
    💻 Developer: C = class_prototypes(Zs, ys, reduce="sum"); for every pair (q, k), input [C_k, Zq_q] (2d) →
    tanh layer → linear → sigmoid r_qk; loss = mean_(q,k) (r_qk − 1[yq = k])². Back through the module to its
    weights and to the input halves; dZs = dC[ys]. Returns {"loss", "grads" (module [dW, db] per layer, flat),
    "dZq", "dZs", "R" (nq, N), "acc"}. O(nq·N·(2d·h)).
    🔬 Technical: Sung et al. (2018) eq. 2–3: r = g_φ(C(f(x_i), f(x_j))) with C concatenation, MSE against one-hot
    labels, K-shot class embedding the element-wise sum. Their g is two convolution blocks and two dense layers on
    feature maps; here a dense module on embeddings.

    Hand-derived: with every module weight 0, every r = σ(0) = 0.5, so for N = 2 and one query the loss is
    (0.25 + 0.25)/2 = 0.25 whatever the embeddings, and the gradient to the embeddings is 0.
    """
    Zq, Zs = np.asarray(Zq, float), np.asarray(Zs, float)
    yq, ys = np.asarray(yq), np.asarray(ys)
    nq, d = Zq.shape
    C = class_prototypes(Zs, ys, n_way, reduce="sum")
    pair = np.concatenate([np.repeat(C[None], nq, 0), np.repeat(Zq[:, None], n_way, 1)], 2).reshape(nq * n_way, 2 * d)
    acts = _forward(rel, pair)
    R = 1 / (1 + np.exp(-acts[-1][:, 0]))
    T = (yq[:, None] == np.arange(n_way)[None, :]).astype(float).ravel()
    loss = float(((R - T) ** 2).mean())
    dlogit = (2 * (R - T) / len(R) * R * (1 - R))[:, None]
    g, dpair = _backward(rel, acts, dlogit)
    dpair = dpair.reshape(nq, n_way, 2 * d)
    dC, dZq = dpair[:, :, :d].sum(0), dpair[:, :, d:].sum(1)
    Ys = (ys[:, None] == np.arange(n_way)[None, :]).astype(float)
    Rm = R.reshape(nq, n_way)
    return {"loss": loss, "grads": [x for gl in g for x in gl], "dZq": dZq, "dZs": Ys @ dC, "R": Rm,
            "acc": float(np.mean(Rm.argmax(1) == yq))}


def _std(m, X):
    F = np.asarray(X, float).reshape(len(X), -1)
    return (F - m["mean"]) / m["scale"]


def fewshot_encode(m, X) -> np.ndarray:
    """The embedding z of each patch from a trained (or untrained) few-shot encoder.

    🗣️ Plain: the dim numbers the network gives a patch; every comparison is made between these, not the pixels.
    💻 Developer: z = enc((flatten(X) − mean)/scale): tanh hidden layer, linear output; (n, dim). O(n·pixels·hidden).
    🔬 Technical: f_θ(x), shared by support and query (the twin, weight-tied encoders of a Siamese architecture).

    Hand-derived: for an untrained m (episodes = 0), z equals tanh(x̃W₁ + b₁)W₂ + b₂ with x̃ the standardised pixels.
    """
    return _forward(m["enc"], _std(m, X))[-1]


def fewshot_fit(X, labels, classes, method: str = "proto", episodes: int = 3000, n_way: int = 5, k_shot: int = 1,
                n_query: int = 15, pairs: int = 64, lr: float = 1e-3, hidden: int = 64, dim: int = 32,
                rel_hidden: int = 8, margin: float = 1.0, tau: float = 1.0, encoder=None, freeze: bool = False,
                seed: int = SEED) -> dict:
    """Train a few-shot encoder (and, for relation networks, its relation module) on episodes from `classes`.

    🗣️ Plain: practise on thousands of small quizzes drawn from the common lesion types. Siamese: two patches at a
    time, same type or not. Prototypical, matching and relation: one example of each of five types, then name more
    patches; what changes is how a patch is compared with the examples (mean point, every example, or a learnt judge).
    💻 Developer: m = {"enc": [pixels → hidden → dim]} (LeCun-normal, default_rng(seed)), 'mean', 'scale' from
    X[labels ∈ classes]; or a copy of `encoder` (then freeze keeps it fixed). Each step, one generator default_rng(seed
    + 1):
      siamese:  `pairs` anchors, each with one same-type partner (never itself) and one of another type, the type
                drawn uniformly; contrastive_pair_loss(margin) on the 2·pairs pairs.
      proto:    sample_episode(N, K, Q); prototype_loss.   matching: matching_loss(tau).
      relation: relation_loss with module [2·dim → rel_hidden → 1] (default_rng(seed + 2)).
    Adam(lr) on the encoder (unless frozen) and the module. Returns m with "method", "hist": per-step "loss", "acc"
    (episode accuracy on the queries; NaN for siamese). O(episodes·images·pixels·hidden).
    🔬 Technical: Hadsell et al. (2006) / Bromley et al. (1993) Siamese; Snell et al. (2017) prototypical; Vinyals et
    al. (2016) matching, without full-context embeddings; Sung et al. (2018) relation. Departures, all fixed here: a
    dense 256 → 64 → 32 tanh encoder, not four convolution blocks; plain Adam, no learning-rate decay. Non-convex;
    no convergence is claimed.

    Hand-derived: episodes = 0 returns the untrained encoder (the same seed gives the same weights twice) with 'mean'
    the per-pixel mean of the training patches and 'scale' their overall SD; a frozen encoder's weights do not move.
    """
    X, labels = np.asarray(X, float), np.asarray(labels)
    tr = np.isin(labels, classes)
    F = X[tr].reshape(tr.sum(), -1)
    if encoder is None:
        m = {"enc": _layers([F.shape[1], hidden, dim], np.random.default_rng(seed)), "mean": F.mean(0),
             "scale": F.std()}
    else:
        m = {"enc": [[W.copy(), b.copy()] for W, b in encoder["enc"]], "mean": encoder["mean"],
             "scale": encoder["scale"]}
    m["method"] = method
    if method == "relation":
        m["rel"] = _layers([2 * dim if encoder is None else m["enc"][-1][0].shape[1] * 2, rel_hidden, 1],
                           np.random.default_rng(seed + 2))
    rng = np.random.default_rng(seed + 1)
    Xs = _std(m, X)
    enc_p = [] if freeze else [x for L in m["enc"] for x in L]
    params = enc_p + ([x for L in m["rel"] for x in L] if method == "relation" else [])
    state, hist = {}, {"loss": [], "acc": []}
    cls = np.asarray(classes)
    rows_tr = np.flatnonzero(tr)
    ci = np.searchsorted(np.sort(cls), labels[rows_tr])                      # each training row's type, as 0..T−1
    order = rows_tr[np.argsort(ci, kind="stable")]
    count = np.bincount(ci, minlength=len(cls))
    start = np.r_[0, np.cumsum(count)[:-1]]
    rank = np.empty(len(rows_tr), int)
    rank[np.argsort(ci, kind="stable")] = np.arange(len(rows_tr)) - start[np.sort(ci)]   # place within its type
    for _ in range(episodes):
        if method == "siamese":
            j = rng.integers(0, len(rows_tr), pairs)                         # anchors
            a, ca = rows_tr[j], ci[j]
            k = rng.integers(0, count[ca] - 1)                               # a same-type partner, never the anchor
            pos = order[start[ca] + k + (k >= rank[j])]
            cb = (ca + rng.integers(1, len(cls), pairs)) % len(cls)          # another type, uniformly
            neg = order[start[cb] + rng.integers(0, count[cb])]
            rows = np.r_[a, pos, neg]
        else:
            s, ys, q, yq, _t = sample_episode(labels, classes, n_way, k_shot, n_query, rng)
            rows = np.r_[s, q]
        acts = _forward(m["enc"], Xs[rows])
        Z = acts[-1]
        if method == "siamese":
            n = len(a)
            r = contrastive_pair_loss(np.r_[Z[:n], Z[:n]], np.r_[Z[n:2 * n], Z[2 * n:]], np.r_[np.ones(n), np.zeros(n)],
                                      margin)
            dZ = np.r_[r["dZa"][:n] + r["dZa"][n:], r["dZb"][:n], r["dZb"][n:]]
            acc, extra = np.nan, []
        else:
            ns = len(s)
            if method == "proto":
                r = prototype_loss(Z[ns:], yq, Z[:ns], ys, n_way)
                extra = []
            elif method == "matching":
                r = matching_loss(Z[ns:], yq, Z[:ns], ys, n_way, tau)
                extra = []
            else:
                r = relation_loss(m["rel"], Z[ns:], yq, Z[:ns], ys, n_way)
                extra = r["grads"]
            dZ, acc = np.r_[r["dZs"], r["dZq"]], r["acc"]
        enc_g = [] if freeze else [x for gl in _backward(m["enc"], acts, dZ)[0] for x in gl]
        if params:
            adam_step(params, enc_g + extra, state, lr)
        hist["loss"].append(r["loss"])
        hist["acc"].append(acc)
    m["hist"] = {k: np.array(v, float) for k, v in hist.items()}
    return m


def fewshot_scores(m, Xq, Xs, ys, n_way: int, rule: str = "prototype", kind: str = "sqeuclidean",
                   tau: float = 1.0, reduce: str = "sum") -> np.ndarray:
    """Scores of every query for every type in one episode (higher = more alike); the predicted type is the argmax.

    🗣️ Plain: how strongly each new patch resembles each type, judged from the shown examples by one of four rules:
    the distance to the type's average example (prototype), to its nearest example (nearest), attention over every
    example (matching), or the learnt judge (relation).
    💻 Developer: Zq, Zs = fewshot_encode (or the raw flattened inputs if m is None).
      prototype: −distance_matrix(Zq, class_prototypes(Zs, ys), kind)
      nearest:   −min over each type's support rows of distance_matrix(Zq, Zs, kind)
      matching:  softmax(cos(Zq, Zs)/τ) summed per type
      relation:  m["rel"] on [sum (or, reduce="mean", mean) of the type's support embeddings, Zq], sigmoid.
    Returns (nq, N). O(nq·ns·d).
    🔬 Technical: with K = 1, prototype and nearest coincide for any distance, and matching's argmax is nearest under
    cosine; the rules differ only when K > 1 (or, for relation, through the module).

    Hand-derived: m None, Xq = [[0, 0]], Xs = [[1, 0], [3, 0], [2, 0]], ys = [0, 0, 1], euclidean: prototype scores
    [−2, −2] (mean of 1 and 3 is 2), nearest [−1, −2]. Relation with a 1-number identity encoder and a module that
    reads only the type's half, r = σ(tanh C): supports 1 and 3 give σ(tanh 4) = 0.730927 (sum), σ(tanh 2) =
    0.723927 (mean).
    """
    if m is None:
        Zq = np.asarray(Xq, float).reshape(len(Xq), -1)
        Zs = np.asarray(Xs, float).reshape(len(Xs), -1)
    else:
        Zq, Zs = fewshot_encode(m, Xq), fewshot_encode(m, Xs)
    ys = np.asarray(ys)
    if rule == "prototype":
        return -distance_matrix(Zq, class_prototypes(Zs, ys, n_way), kind)
    if rule == "nearest":
        D = distance_matrix(Zq, Zs, kind)
        return np.column_stack([-D[:, ys == k].min(1) for k in range(n_way)])
    if rule == "matching":
        A = _softmax((_unit(Zq)[0] @ _unit(Zs)[0].T) / tau)
        return A @ (ys[:, None] == np.arange(n_way)[None, :]).astype(float)
    if rule == "relation":
        C = class_prototypes(Zs, ys, n_way, reduce=reduce)
        nq, d = Zq.shape
        pair = np.concatenate([np.repeat(C[None], nq, 0), np.repeat(Zq[:, None], n_way, 1)], 2).reshape(-1, 2 * d)
        return (1 / (1 + np.exp(-_forward(m["rel"], pair)[-1][:, 0]))).reshape(nq, n_way)
    raise ValueError("rule must be prototype, nearest, matching or relation")


def episode_accuracy(m, X, eps, rule: str = "prototype", kind: str = "sqeuclidean", tau: float = 1.0,
                     reduce: str = "sum") -> dict:
    """Score a model on a list of episodes: the share of each episode's queries given their true type.

    🗣️ Plain: mark every practice quiz; the score of a quiz is the share of its questions answered right.
    💻 Developer: for each (s, ys, q, yq, types) in eps: pred = argmax fewshot_scores(m, X[q], X[s], ys, N, rule,
    kind, tau, reduce); returns {"acc" (episodes,), "pred" list, "true" list}. Ties go to the lower type. O(episodes·N·(K + Q)·
    encode).
    🔬 Technical: the N-way K-shot accuracy averaged over episodes (Vinyals et al. 2016); chance is 1/N.

    Hand-derived: m None, X = [[0], [1], [10], [11]] (as (4, 1) rows), one episode s = [0, 2], ys = [0, 1], q = [1, 3],
    yq = [0, 1]: both queries nearest their own type's support, acc [1.0].
    """
    X = np.asarray(X, float)
    acc, preds, trues = [], [], []
    for s, ys, q, yq, _t in eps:
        n_way = int(ys.max()) + 1
        p = fewshot_scores(m, X[q], X[s], ys, n_way, rule, kind, tau, reduce).argmax(1)
        acc.append(np.mean(p == yq))
        preds.append(p)
        trues.append(yq)
    return {"acc": np.array(acc), "pred": preds, "true": trues}
