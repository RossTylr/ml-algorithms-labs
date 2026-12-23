"""shared.methods.graphembed — graph embeddings from scratch (module 13, Graph & Network, 03 Graph Embeddings,
13.03.01): node2vec's second-order random walk (Grover and Leskovec 2016), of which DeepWalk's uniform walk (Perozzi,
Al-Rfou and Skiena 2014) is the case p = q = 1; the walks as a corpus for skip-gram with negative sampling
(embeddings.word2vec), so that every unit gets a vector; links held out for link prediction, with unlinked pairs to
score them against; pair scores; the graph autoencoder (Kipf and Welling 2016), a two-layer graph convolutional encoder
with an inner-product decoder trained to rebuild the table of links; and the rotation that best lines up two runs'
vectors (orthogonal Procrustes).

Conventions. A graph is an undirected n × n table A (a NumPy array or a SciPy sparse matrix) with A[i, j] = A[j, i] ≥ 0
the weight of the link between units i and j and 0 for no link; a referral network enters as (A + Aᵀ > 0). A walk is
a row of unit indices, its start first, with −1 in the places a walk could not reach (only a unit with no links stops
a walk, since an undirected walk can always step back). A pair is a row (i, j) with i < j. An embedding Z is n × d,
one row per unit, in unit order. Cosine similarity is the dot product of rows scaled to length 1.

Randomness. random_walks draws from one numpy Generator (default_rng(seed)): first the order of the starts in each
pass, then every step, in a fixed order, so a seed fixes the walks. The walk loop is compiled with numba when it is
installed; otherwise the same Python runs, more slowly, with the same Generator and so the same walks. gae_fit draws
only its starting weights; its training is deterministic full-batch gradient descent with Adam."""
from __future__ import annotations

import time
from functools import lru_cache

import numpy as np
from scipy import sparse

from . import embeddings as em
from .autoencoders import adam_step

__all__ = ["step_probabilities", "random_walks", "walk_corpus", "node2vec", "split_links", "pair_scores",
           "link_heuristics", "gcn_norm", "gae_loss_grad", "gae_fit", "procrustes"]

SEED = 42


def _csr(A) -> sparse.csr_array:
    """A as a symmetric, non-negative CSR matrix with sorted column indices and no stored zeros."""
    G = sparse.csr_array(A, dtype=float)
    if G.ndim != 2 or G.shape[0] != G.shape[1]:
        raise ValueError("A must be a square n × n table")
    if G.nnz and G.data.min() < 0:
        raise ValueError("link weights must be non-negative")
    if abs(G - G.T).sum() > 1e-9 * max(1.0, abs(G).sum()):
        raise ValueError("A must be symmetric: pass (A + A.T > 0) for a referral (directed) network")
    G.eliminate_zeros()
    G.sort_indices()
    return G


def step_probabilities(A, v: int, t: int | None = None, p: float = 1.0, q: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Where a node2vec walk standing at unit v goes next, having just come from unit t → (v's neighbours, the chance
    of stepping to each).

    🗣️ Plain: a walker moves from unit to unit along the links of the referral network. Plain DeepWalk picks the next
    unit at random among the current unit's partners. node2vec remembers the unit it has just left (t) and tilts the
    choice with two dials. Going straight back to t is weighted 1/p (the *return* dial p). Moving to a partner that is
    also linked to t, so staying close to where the walker was, is weighted 1. Moving to a partner that t has no link
    with, so heading away, is weighted 1/q (the *in-out* dial q). With q below 1 the walker heads outwards, like a
    search that goes deep; with q above 1 it circles near t, like a search that stays broad and local. p = q = 1 is
    DeepWalk's plain random choice.
    💻 Developer: x = neighbours of v (ascending); α_x = 1/p if x = t, 1 if A[t, x] > 0, else 1/q; π_x = α_x·A[v, x];
    return x, π/Σπ. t = None (the first step of a walk) gives π_x = A[v, x]. O(deg v) with a dense row of A.
    🔬 Technical: the second-order transition P(c_i = x | c_{i−1} = v, c_{i−2} = t) = α_pq(t, x)·w_vx / Z with
    α_pq(t, x) = 1/p, 1, 1/q for d_tx = 0, 1, 2 (Grover and Leskovec 2016, §3.2.2); d_tx ≤ 2 because t and x are both
    neighbours of v, so two dials are enough. The walk on directed edges (t, v) is a first-order Markov chain.

    Hand-derived: the paper's Figure 2, links t–v, t–x1, v–x1, v–x2, v–x3 (units 0 = t, 1 = v, 2 = x1, 3 = x2, 4 = x3):
    at v after t with p = 2, q = 0.5 the weights are 1/2, 1, 2, 2 for t, x1, x2, x3, so the chances are 0.090909,
    0.181818, 0.363636, 0.363636; with p = q = 1, or with no t, each is 0.25.
    """
    G = _csr(A)
    a, b = G.indptr[v], G.indptr[v + 1]
    x, w = G.indices[a:b].astype(int), G.data[a:b]
    if b == a:
        raise ValueError(f"unit {v} has no links: a walk cannot leave it")
    if t is None:
        alpha = np.ones(len(x))
    else:
        if G[[t], [v]][0] <= 0:
            raise ValueError(f"t = {t} is not a neighbour of v = {v}: the walk cannot have come from it")
        near = np.asarray(G[[t] * len(x), x]).ravel() > 0
        alpha = np.where(x == t, 1.0 / p, np.where(near, 1.0, 1.0 / q))
    pi = alpha * w
    return x, pi / pi.sum()


def _walks(indptr, indices, weights, starts, length, p, q, rng, out, buf):
    """Every walk, in place in `out`: first step ∝ w, then node2vec's second-order step; −1 after a dead end."""
    for w in range(len(starts)):
        u = starts[w]
        out[w, 0] = u
        t, v = -1, u
        for s in range(1, length):
            a, b = indptr[v], indptr[v + 1]
            if b == a:
                break
            tot = 0.0
            for k in range(a, b):
                x = indices[k]
                al = 1.0
                if t >= 0:
                    if x == t:
                        al = 1.0 / p
                    else:
                        lo, hi, near = indptr[t], indptr[t + 1] - 1, False
                        while lo <= hi:                         # is x a neighbour of t? (sorted indices)
                            mid = (lo + hi) // 2
                            y = indices[mid]
                            if y == x:
                                near = True
                                break
                            if y < x:
                                lo = mid + 1
                            else:
                                hi = mid - 1
                        al = 1.0 if near else 1.0 / q
                buf[k - a] = al * weights[k]
                tot += buf[k - a]
            r = rng.random() * tot
            nxt, c = indices[b - 1], 0.0
            for k in range(a, b):
                c += buf[k - a]
                if r < c:
                    nxt = indices[k]
                    break
            out[w, s] = nxt
            t, v = v, nxt
    return 0


@lru_cache(maxsize=1)
def _compiled():
    """_walks as machine code if numba is installed; otherwise the same Python."""
    try:
        from numba import njit
    except ImportError:
        return _walks
    return njit(nogil=True)(_walks)


def random_walks(A, n_walks: int = 10, length: int = 80, p: float = 1.0, q: float = 1.0, seed: int = SEED,
                 compiled: bool = True) -> np.ndarray:
    """n_walks random walks from every unit, each `length` units long (its start included) → an
    (n_walks·n) × length table of unit indices.

    🗣️ Plain: start a walker at every unit in turn, in a shuffled order, and let it take `length` − 1 steps along the
    links, choosing each step as step_probabilities says; do the whole round n_walks times. Each walk is a "sentence"
    whose "words" are units: units that keep turning up close together in walks are units the network puts close
    together. A unit with no links cannot be left, so its walk is the unit alone.
    💻 Developer: for each pass: order = rng.permutation(n); for each start u: walk = [u]; first step ∝ A[u, ·]; then
    step_probabilities(A, v, t, p, q) by inverse-CDF sampling with one rng.random() per step; −1 fills a walk that
    stopped. Neighbours are visited in ascending order, and "is x linked to t" is a binary search in t's sorted list.
    Returns int64 (n_walks·n) × length. O(n_walks·n·length·deg·log deg) time, O(n_walks·n·length) memory.
    compiled=False runs the plain-Python loop (same Generator, same walks), for testing.
    🔬 Technical: the sampling strategy S of node2vec's Algorithm 1 (Grover and Leskovec 2016) with exact sampling in
    place of the paper's precomputed alias tables, which give the same distribution: r walks of fixed length from every
    node, so the start-node bias of a single walk is offset. With p = q = 1, α ≡ 1 and the walk is DeepWalk's
    first-order walk with transition w_vx/Σ_y w_vy (Perozzi, Al-Rfou and Skiena 2014). Here `length` counts the start,
    as the paper's reference code does; the paper's pseudocode appends l units after the start.

    Hand-derived: on the path 0–1–2 every walk of length 3 from unit 0 is [0, 1, ·] with the third unit 0 or 2; with
    p = 1, q = 1 each comes half the time; with p = 4 (q = 1) the walk returns to 0 with chance (1/4)/(1/4 + 1) = 0.2.
    A unit with no links gives [u, −1, −1].
    """
    G = _csr(A)
    n = G.shape[0]
    if n_walks < 1 or length < 1 or p <= 0 or q <= 0:
        raise ValueError("n_walks and length must be at least 1; p and q must be positive")
    rng = np.random.default_rng(seed)
    starts = np.concatenate([rng.permutation(n) for _ in range(n_walks)]).astype(np.int64)
    out = -np.ones((len(starts), int(length)), dtype=np.int64)
    deg = np.diff(G.indptr)
    fn = _compiled() if compiled else _walks
    fn(G.indptr.astype(np.int64), G.indices.astype(np.int64), G.data.astype(float), starts, int(length), float(p),
       float(q), rng, out, np.zeros(max(int(deg.max()) if n else 1, 1)))
    return out


def walk_corpus(walks, n: int) -> dict:
    """Walks as the corpus embeddings.word2vec reads: one "note" per walk, its "words" the unit indices.

    🗣️ Plain: hand the walks to the word-embedding method as if each were a sentence and each unit a word. The
    vocabulary is every unit, numbered as in the network, so the vectors come back in unit order.
    💻 Developer: rows = [w[w ≥ 0] for w in walks]; ids = rows end to end; starts = cumulative row lengths; vocab =
    list(range(n)); counts = bincount(ids, minlength=n). The same dict embeddings.encode returns, so a window never
    crosses from one walk into the next. O(total steps).
    🔬 Technical: the walk corpus 𝒲 of DeepWalk and node2vec, the input of skip-gram (Mikolov et al. 2013b); a unit's
    count is how often walks visit it, which for long walks on a connected undirected graph is proportional to its
    degree (the walk's stationary distribution when p = q = 1).

    Hand-derived: walks [[0, 1, 2], [3, −1, −1]], n = 5 → ids [0, 1, 2, 3], starts [0, 3, 4], vocab [0, 1, 2, 3, 4],
    counts [1, 1, 1, 1, 0].
    """
    walks = np.atleast_2d(np.asarray(walks, dtype=np.int64))
    rows = [w[w >= 0] for w in walks]
    ids = np.concatenate(rows).astype(np.int64) if rows else np.zeros(0, np.int64)
    starts = np.concatenate([[0], np.cumsum([len(r) for r in rows])]).astype(np.int64)
    return {"ids": ids, "starts": starts, "vocab": list(range(n)), "counts": np.bincount(ids, minlength=n)}


def node2vec(A, dim: int = 16, n_walks: int = 10, length: int = 80, window: int = 10, p: float = 1.0,
             q: float = 1.0, negative: int = 5, epochs: int = 1, lr: float = 0.025, seed: int = SEED) -> dict:
    """node2vec (DeepWalk when p = q = 1): random walks, then skip-gram with negative sampling on them → one vector
    per unit.

    🗣️ Plain: walk the network many times (random_walks), then treat the walks as sentences and units as words, and
    learn a list of `dim` numbers for every unit by the word-embedding guessing game: is this pair of units a pair
    that turned up within `window` steps of each other in a walk, or a made-up pair? Units that keep turning up near
    each other end up with vectors that point the same way. The vectors are not measurements of anything: the numbers
    themselves change from run to run; only how units sit relative to one another carries information.
    💻 Developer: walks = random_walks(A, n_walks, length, p, q, seed); m = embeddings.word2vec(walk_corpus(walks, n),
    dim, window, negative, epochs, lr, seed=seed). Returns {'W' (n × dim, the unit vectors), 'C' (the context
    vectors), 'loss', 'walks', 'seconds' {'walks', 'training'} (wall-clock)}. A unit with no links keeps its random
    starting vector. Time O(n_walks·n·length·(walk step + window·(negative + 1)·dim)).
    🔬 Technical: maximises Σ_u Σ_{n ∈ N_S(u)} [log σ(f(n)·f(u)) + Σ_k log σ(−f(n_k)·f(u))] over the walk windows, the
    negative-sampling form of the paper's Eq. 2, with separate input (W) and context (C) vectors as in word2vec, k
    noise units drawn ∝ visits^¾ (Grover and Leskovec 2016, §3; Mikolov et al. 2013b). Qiu et al. (2018) show that
    DeepWalk with negative sampling implicitly factorises a shifted log of a window-averaged walk matrix; the objective
    is non-convex and SGD gives no guarantee of a global optimum, nor of the same vectors from two seeds.

    Hand-derived: two triangles with no link between them, {0, 1, 2} and {3, 4, 5}: a walk never leaves its triangle,
    so after training every cosine inside a triangle exceeds every cosine between them; the result equals
    embeddings.word2vec run on walk_corpus(random_walks(A, …, seed), 6) with the same settings and seed.
    """
    n = _csr(A).shape[0]
    t0 = time.perf_counter()
    walks = random_walks(A, n_walks, length, p, q, seed)
    t1 = time.perf_counter()
    m = em.word2vec(walk_corpus(walks, n), dim=dim, window=window, negative=negative, epochs=epochs, lr=lr, seed=seed)
    t2 = time.perf_counter()
    return {"W": m["W"], "C": m["C"], "loss": m["loss"], "walks": walks, "seconds": {"walks": t1 - t0, "training": t2 - t1}}


def split_links(A, test: float = 0.1, val: float = 0.05, negatives: int = 5, seed: int = SEED,
                train_decoys: bool = False) -> dict:
    """Hold out a share of the links for testing and validation, and draw unlinked pairs to score them against.

    🗣️ Plain: to judge whether unit vectors can *predict* links, hide some links before learning, then ask the
    vectors to pick them out from pairs of units that have no link at all. Links are hidden in random order, but a
    link is kept if hiding it would leave one of its units with no link, since a unit with no links gets no vector
    worth the name. For every hidden link, `negatives` pairs with no link in the whole network are drawn as decoys;
    with train_decoys, as many again for every link kept, to train a classifier on.
    💻 Developer: links (i < j) in random order; hide a link while both its units keep at least one link, until
    round((test + val)·m) are hidden (fewer if the rule runs out); the first round(test·m) are 'test', the rest 'val'.
    Decoys: uniform random pairs i < j, unlinked in A, distinct, none used twice. Returns {'train' (A without the
    hidden links, symmetric), 'test', 'val', 'test_neg', 'val_neg', 'train_neg' (k × 2 int arrays; 'train_neg' empty
    unless train_decoys), 'skipped' (links passed over by the rule)}. O(m + decoys) expected time when the network is
    sparse.
    🔬 Technical: the protocol of link-prediction studies (Grover and Leskovec 2016, §4.7: hold out links keeping the
    rest of the network usable; negatives drawn from non-edges; Kipf and Welling 2016: 85/5/10 train/validation/test).
    The rule makes held-out links a biased sample: a link of a unit with one link is never held out. Decoys are
    unlinked in the full network, so a hidden link is never drawn as a decoy; AUC does not depend on the decoy ratio in
    expectation.

    Hand-derived: the path 0–1–2–3 (links 0–1, 1–2, 2–3) with test = 1/3, val = 0: only 1–2 can be hidden (hiding 0–1
    or 2–3 would leave unit 0 or 3 with no link), so 'test' is [[1, 2]] and 'train' keeps 0–1 and 2–3; with
    negatives = 1 the decoy is one of the unlinked pairs 0–2, 0–3, 1–3.
    """
    G = _csr(A)
    n = G.shape[0]
    rng = np.random.default_rng(seed)
    U = sparse.triu(G, k=1).tocoo()
    iu, ju = U.row.astype(int), U.col.astype(int)
    m = len(iu)
    deg = np.diff(G.indptr).astype(int)
    want, n_test = int(round((test + val) * m)), int(round(test * m))
    held, skipped = [], 0
    for e in rng.permutation(m):
        if len(held) == want:
            break
        i, j = iu[e], ju[e]
        if deg[i] > 1 and deg[j] > 1:
            held.append(e)
            deg[i] -= 1
            deg[j] -= 1
        else:
            skipped += 1
    held = np.array(held, dtype=int)
    T = G.tolil()
    for e in held:
        T[iu[e], ju[e]] = 0
        T[ju[e], iu[e]] = 0
    train = sparse.csr_array(T)
    train.eliminate_zeros()
    pos = np.c_[iu[held], ju[held]].astype(int).reshape(-1, 2)
    k_neg = negatives * len(held) + (negatives * (m - len(held)) if train_decoys else 0)
    if k_neg > n * (n - 1) // 2 - m:
        raise ValueError("not enough unlinked pairs for the decoys asked for")
    linked = set(zip(iu.tolist(), ju.tolist()))
    seen, neg = set(), []
    while len(neg) < k_neg:
        i, j = rng.integers(n, size=2)
        i, j = (int(i), int(j)) if i < j else (int(j), int(i))
        if i != j and (i, j) not in linked and (i, j) not in seen:
            seen.add((i, j))
            neg.append((i, j))
    neg = np.array(neg, dtype=int).reshape(-1, 2)
    out_train = train.toarray() if not sparse.issparse(A) else train
    k_held = negatives * len(held)
    return {"train": out_train, "test": pos[:n_test], "val": pos[n_test:], "test_neg": neg[:negatives * n_test],
            "val_neg": neg[negatives * n_test:k_held], "train_neg": neg[k_held:], "skipped": skipped}


def pair_scores(Z, pairs, how: str = "cosine") -> np.ndarray:
    """How strongly an embedding says each pair of units belongs together: the cosine of their vectors, or the dot
    product.

    🗣️ Plain: two units whose vectors point the same way score 1 on the cosine; at right angles, 0; opposite, −1. The
    dot product also grows with the vectors' lengths, so busy units, whose vectors tend to be longer, score higher.
    A link predictor flags the pairs with the highest scores.
    💻 Developer: Z[i]·Z[j] ("dot") or that divided by ‖Z[i]‖‖Z[j]‖ ("cosine") for each row (i, j) of pairs;
    O(len(pairs)·d).
    🔬 Technical: s(i, j) = z_iᵀz_j, the inner-product decoder of the graph autoencoder (Kipf and Welling 2016), or
    cos(z_i, z_j); the cosine is invariant to rescaling each vector and the dot product to none but rotations.

    Hand-derived: Z = [[1, 0], [1, 1], [0, 2]], pairs [[0, 1], [1, 2]] → dot [1, 2], cosine [0.707107, 0.707107].
    """
    Z, P = np.asarray(Z, float), np.atleast_2d(np.asarray(pairs, int))
    s = (Z[P[:, 0]] * Z[P[:, 1]]).sum(1)
    if how == "dot":
        return s
    if how != "cosine":
        raise ValueError("how is 'cosine' or 'dot'")
    nrm = np.linalg.norm(Z, axis=1)
    if (nrm[P.ravel()] == 0).any():
        raise ValueError("a zero vector has no direction")
    return s / (nrm[P[:, 0]] * nrm[P[:, 1]])


def link_heuristics(A, pairs) -> dict:
    """The four neighbourhood scores node2vec's paper sets against learnt vectors (its Table 3), for each pair: common
    neighbours, Jaccard's coefficient, Adamic–Adar and preferential attachment.

    🗣️ Plain: rules of thumb for "will these two units link?" that need no learning. *Common neighbours*: how many
    partners the two share. *Jaccard*: the same count as a share of all the partners either has. *Adamic–Adar*: shared
    partners again, but a shared partner who links to few units counts for more than a busy one, as a shared friend
    with few friends says more. *Preferential attachment*: the two units' numbers of links multiplied, so busy units
    are expected to link to each other.
    💻 Developer: N(u) = partners of u in A (binary); CN = |N(u) ∩ N(v)|; J = CN/|N(u) ∪ N(v)| (0 when both are
    empty); AA = Σ_{w ∈ N(u) ∩ N(v)} 1/ln|N(w)|; PA = |N(u)|·|N(v)|. Returns {'common', 'jaccard', 'adamic_adar',
    'preferential'}, one array each. O(n²) memory for A @ A, O(n³) time dense.
    🔬 Technical: the scores of Liben-Nowell and Kleinberg (2007) as listed by Grover and Leskovec (2016, Table 3);
    a shared neighbour has at least two links, so ln|N(w)| ≥ ln 2 > 0. They see only two steps of the network and
    count each link once, whatever its volume.

    Hand-derived: links 0–1, 0–2, 1–3, 2–3, 3–4. Pair (0, 3): CN 2, Jaccard 2/3, Adamic–Adar 2/ln 2 = 2.885390, PA 6;
    pair (1, 2): CN 2, Jaccard 1, Adamic–Adar 1/ln 2 + 1/ln 3 = 2.352934, PA 4; pair (0, 4): 0, 0, 0, 2.
    """
    G = (_csr(A).toarray() > 0).astype(float)
    P = np.atleast_2d(np.asarray(pairs, int))
    k = G.sum(1)
    inv = np.divide(1.0, np.log(k), out=np.zeros_like(k), where=k > 1)
    i, j = P[:, 0], P[:, 1]
    cn = (G[i] * G[j]).sum(1)
    union = k[i] + k[j] - cn
    return {"common": cn, "jaccard": np.divide(cn, union, out=np.zeros_like(cn), where=union > 0),
            "adamic_adar": (G[i] * G[j] * inv).sum(1), "preferential": k[i] * k[j]}


def gcn_norm(A) -> np.ndarray:
    """The graph autoencoder's mixing table: A with a self-link added at every unit, each entry divided by the square
    roots of its two units' link counts (self-link included).

    🗣️ Plain: one layer of the autoencoder replaces each unit's numbers with a weighted average over itself and its
    partners. A partner's share is shrunk by both units' numbers of links, so a busy hub does not drown out everyone
    it touches.
    💻 Developer: Ã = A + I; d = Ã.sum(1); return Ã / √(d_i d_j). Dense n × n; O(n²) memory.
    🔬 Technical: Â = D̃^{−1/2}(A + I)D̃^{−1/2}, the renormalised propagation rule of graph convolutional networks
    (Kipf and Welling 2017); symmetric, with eigenvalues in (−1, 1].

    Hand-derived: the path 0–1–2 has Ã's row sums 2, 3, 2, so Â[0, 0] = 1/2, Â[0, 1] = 1/√6 = 0.408248,
    Â[1, 1] = 1/3, Â[0, 2] = 0.
    """
    G = _csr(A).toarray()
    At = G + np.eye(len(G))
    r = 1.0 / np.sqrt(At.sum(1))
    return At * r[:, None] * r[None, :]


def _glorot(rng, a: int, b: int) -> np.ndarray:
    s = np.sqrt(6.0 / (a + b))
    return rng.uniform(-s, s, (a, b))


def gae_loss_grad(A_hat, X, Y, W0, W1, pos_weight: float, norm: float) -> dict:
    """The graph autoencoder's loss on the table of links, and its gradients with respect to the two weight tables.

    🗣️ Plain: the encoder mixes each unit's starting numbers with its partners' twice (gcn_norm), the second time
    down to a few numbers per unit, its vector. The decoder guesses a link between two units from their two vectors
    (multiply entry by entry and add up). The loss scores every guess against the table being rebuilt, a link or no
    link for every pair of units, with the rare links weighted up so they count as much as all the empty pairs
    together.
    💻 Developer: H = relu(Â X W0); Z = Â H W1; S = Z Zᵀ; loss = norm·mean(pos_weight·Y·softplus(−S) + (1 − Y)·
    softplus(S)); G = norm/n²·(σ(S)(1 − Y + pos_weight·Y) − pos_weight·Y); dZ = (G + Gᵀ)Z; dW1 = (ÂH)ᵀdZ;
    dW0 = (ÂX)ᵀ[(Â dZ W1ᵀ) ⊙ 1(ÂXW0 > 0)]. Returns {'loss', 'Z', 'dW0', 'dW1'}. O(n²·(d + h) + n·f·h) with dense Â.
    🔬 Technical: the weighted cross-entropy of Kipf and Welling (2016), L = (norm/n²) Σ_ij [w⁺Y_ij(−log σ(s_ij)) +
    (1 − Y_ij)(−log(1 − σ(s_ij)))], s_ij = z_iᵀz_j, with Y = A + I, w⁺ = (n² − ΣA)/ΣA and norm = n²/(2(n² − ΣA))
    as in their code; non-convex in (W0, W1).

    Hand-derived: one unit, Â = [[1]], X = [[1]], Y = [[1]], W0 = [[1]], W1 = [[1]], pos_weight = 1, norm = 1: Z = 1,
    S = 1, loss = softplus(−1) = 0.313262; G = σ(1) − 1 = −0.268941, dZ = 2·G = −0.537883, so dW1 = −0.537883 and
    dW0 = −0.537883.
    """
    A_hat, X, Y = np.asarray(A_hat, float), np.asarray(X, float), np.asarray(Y, float)
    n = len(A_hat)
    AX = A_hat @ X
    P = AX @ W0
    H = np.maximum(P, 0.0)
    AH = A_hat @ H
    Z = AH @ W1
    S = Z @ Z.T
    loss = norm * float(np.mean(pos_weight * Y * np.logaddexp(0.0, -S) + (1 - Y) * np.logaddexp(0.0, S)))
    sig = 0.5 * (1.0 + np.tanh(0.5 * S))
    G = norm / (n * n) * (sig * (1 - Y + pos_weight * Y) - pos_weight * Y)
    dZ = (G + G.T) @ Z
    dW1 = AH.T @ dZ
    dW0 = AX.T @ ((A_hat @ (dZ @ W1.T)) * (P > 0))
    return {"loss": loss, "Z": Z, "dW0": dW0, "dW1": dW1}


def gae_fit(A, dim: int = 16, hidden: int = 32, epochs: int = 200, lr: float = 0.01, features=None, seed: int = SEED,
            keep=()) -> dict:
    """The graph autoencoder (GAE): learn each unit's vector so that the vectors rebuild the table of links.

    🗣️ Plain: an autoencoder squeezes something through a narrow middle and is trained to rebuild it. Here the thing
    rebuilt is the whole referral table, a link or no link for every pair of units, and the narrow middle is a short
    vector per unit. The encoder starts each unit from its own label only (no other facts about it) and averages over
    partners twice; the decoder guesses a link from two vectors. Training nudges the weights, many times over, until
    the guesses match the table. A table rebuilt well is not the same as links predicted well: the links being
    predicted are, to the training, empty pairs to be rebuilt as empty.
    💻 Developer: Â = gcn_norm(A); X = I (no features) unless given; W0 (f × hidden), W1 (hidden × dim) Glorot
    uniform from default_rng(seed); for each epoch: gae_loss_grad, then autoencoders.adam_step (lr, b1 0.9, b2 0.999).
    Returns {'Z' (n × dim after the last step), 'loss' (per epoch, before its step), 'keep' {epoch: Z after that many
    steps} for the epochs listed, 'W0', 'W1'}. epochs = 0 returns the starting Z. O(epochs·n²·(dim + hidden)) time
    with X = I; O(n²) memory.
    🔬 Technical: GAE of Kipf and Welling (2016): Z = Â ReLU(Â X W0) W1, p(A_ij = 1 | Z) = σ(z_iᵀz_j), trained on the
    weighted cross-entropy of gae_loss_grad with labels A + I, full batch, Adam, no dropout; their defaults are hidden
    32, dim 16, lr 0.01, 200 epochs. With X = I the first layer is a free n × hidden table, so the model can memorise
    the training links; nothing in the loss rewards scoring held-out links above other empty pairs.

    Hand-derived: epochs = 0 gives Z = Â relu(Â W0) W1 from the Glorot start (W0, W1 returned); on two triangles
    joined by the link 2–3, 200 epochs rebuild the table: every linked pair outscores every unlinked pair (σ(z_iᵀz_j)).
    """
    G = _csr(A).toarray()
    G = (G > 0).astype(float)
    n = len(G)
    A_hat = gcn_norm(G)
    X = np.eye(n) if features is None else np.asarray(features, float)
    rng = np.random.default_rng(seed)
    W0, W1 = _glorot(rng, X.shape[1], hidden), _glorot(rng, hidden, dim)
    s = float(G.sum())
    pos_weight, norm = (n * n - s) / s, n * n / (2.0 * (n * n - s))
    Y = G + np.eye(n)
    state, loss, kept, keep = {}, np.zeros(epochs), {}, set(int(e) for e in keep)
    for e in range(epochs):
        r = gae_loss_grad(A_hat, X, Y, W0, W1, pos_weight, norm)
        loss[e] = r["loss"]
        adam_step([W0, W1], [r["dW0"], r["dW1"]], state, lr=lr)
        if e + 1 in keep:
            kept[e + 1] = A_hat @ np.maximum(A_hat @ X @ W0, 0.0) @ W1
    Z = A_hat @ np.maximum(A_hat @ X @ W0, 0.0) @ W1
    return {"Z": Z, "loss": loss, "keep": kept, "W0": W0, "W1": W1}


def procrustes(Z_from, Z_to) -> dict:
    """The rotation (or reflection) that lines one run's vectors up with another's as closely as possible.

    🗣️ Plain: two runs of an embedding can give the same picture turned round, so their numbers differ even when the
    units sit the same way relative to one another. Turn the first picture, without stretching it, until it lies as
    close as it can to the second; whatever distance is left is real disagreement between the runs.
    💻 Developer: M = Z_fromᵀ Z_to; U, s, Vᵀ = svd(M); R = U Vᵀ; aligned = Z_from R; residual = ‖Z_from R − Z_to‖ /
    ‖Z_to‖ (Frobenius). Returns {'R', 'aligned', 'residual'}. O(n·d² + d³).
    🔬 Technical: orthogonal Procrustes (Schönemann 1966): argmin over RᵀR = I of ‖Z_from R − Z_to‖_F is U Vᵀ from the
    SVD of Z_fromᵀ Z_to. Rotations keep every dot product and cosine within a run, so anything that changes cosines
    between runs is not removed by R.

    Hand-derived: Z_to = [[1, 0], [0, 2]] and Z_from = Z_to turned a quarter turn, [[0, 1], [−2, 0]]: R = [[0, −1],
    [1, 0]] turns it back, aligned = Z_to, residual 0.
    """
    Z_from, Z_to = np.asarray(Z_from, float), np.asarray(Z_to, float)
    U, _, Vt = np.linalg.svd(Z_from.T @ Z_to)
    R = U @ Vt
    aligned = Z_from @ R
    return {"R": R, "aligned": aligned, "residual": float(np.linalg.norm(aligned - Z_to) / np.linalg.norm(Z_to))}
