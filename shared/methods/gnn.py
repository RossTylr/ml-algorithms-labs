"""shared.methods.gnn — message-passing graph neural networks from scratch (module 20, 01 Message Passing, 20.01.01):
one layer that collects numbers from a unit's partners and passes them on, in its four best-known forms (GCN, Kipf and
Welling 2017; GraphSAGE with the mean, Hamilton, Ying and Leskovec 2017; GAT, Veličković et al. 2018; GIN, Xu et al.
2019), trained together for node classification by hand-written gradients; the Weisfeiler–Leman colouring that bounds
what any of them can tell apart; a measure of over-smoothing; and spreading known labels along links, the yardstick
with nothing to train.

Conventions. A graph is an undirected n × n table A (NumPy or SciPy sparse), A[i, j] = A[j, i] = 1 for a link and 0
for none; weights are dropped. H is n × f, one row per unit. X = None stands for the identity (each unit's only input is
its own name): the first weight table then has one row per unit, no product with the identity is formed, and the model
cannot be used on units it was not trained with. y holds class numbers 0..k−1; train and val are arrays of units.

What is left out of the papers' models: dropout, batch normalisation (GIN), row normalisation of the output and sampling
of partners (GraphSAGE), ELU (GAT; ReLU here). Every layer has an intercept, which GCN's equation does not.

Cost. Mixing is a sparse product: O((n + links)·width) per layer. Nothing here forms a dense n × n table."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .autoencoders import adam_step

__all__ = ["mixing", "gnn_init", "gnn_forward", "gnn_loss_grad", "gnn_fit", "wl_colours", "spread", "spread_labels"]

SEED = 42
KINDS = ("gcn", "sage", "gat", "gin")


def _graph(A) -> sparse.csr_array:
    G = sparse.csr_array(A, dtype=float)
    if G.shape[0] != G.shape[1] or abs(G - G.T).sum() > 1e-9:
        raise ValueError("A must be a symmetric n × n table: pass (A + A.T > 0) for a referral (directed) network")
    G.setdiag(0.0)
    G.eliminate_zeros()
    G.sort_indices()
    G.data[:] = 1.0
    return G


def mixing(A, kind: str = "gcn") -> sparse.csr_array:
    """The table P that one message-passing step multiplies by: row i holds the weight unit i gives each unit's numbers.

    🗣️ Plain: who listens to whom, and how loudly. GCN: a unit hears itself and its partners, each voice turned down by
    how many links both ends have. GraphSAGE (mean): it hears the plain average of its partners, and keeps its own numbers
    apart. GIN: it hears the total of its partners, so three partners sound louder than one. GAT starts from the list
    of itself and its partners and learns the loudness.
    💻 Developer: Ã = A + I, d̃ = Ã.sum(1). 'gcn' Ã_ij/√(d̃_i d̃_j); 'sage' A_ij/d_i (an empty row for a unit with no
    links); 'gin' A; 'gat' Ã (the pattern attention is spread over). Returns CSR; O(n + links) time and memory.
    🔬 Technical: 'gcn' is the renormalised D̃^{−1/2}ÃD̃^{−1/2}, symmetric with eigenvalues in (−1, 1]; 'sage' is the
    random-walk matrix D^{−1}A, which loses the degree; 'gin' is the sum, which keeps it.

    Hand-derived: the path 0–1–2: gcn [0,1] = 1/√6 = 0.408248 and [1,1] = 1/3; sage row 1 = (1/2, 0, 1/2); gin row 1 =
    (1, 0, 1); gat row 1 = (1, 1, 1).
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    G = _graph(A)
    if kind == "gin":
        return G
    if kind == "sage":
        d = np.asarray(G.sum(1)).ravel()
        return sparse.csr_array(sparse.diags_array(1.0 / np.maximum(d, 1.0)) @ G)
    G = sparse.csr_array(G + sparse.eye_array(G.shape[0]))
    G.sort_indices()
    if kind == "gat":
        return G
    r = sparse.diags_array(1.0 / np.sqrt(np.asarray(G.sum(1)).ravel()))
    return sparse.csr_array(r @ G @ r)


def _glorot(rng, a: int, b: int) -> np.ndarray:
    s = np.sqrt(6.0 / (a + b))
    return rng.uniform(-s, s, (a, b))


def gnn_init(sizes, kind: str = "gcn", heads: int = 1, seed: int = SEED) -> list:
    """Starting weights for a message-passing network: a list with one dict of arrays per layer.

    🗣️ Plain: before training, every layer's dials are set to small random values, so that no two dials start out doing the
    same job.
    💻 Developer: sizes = [f, hidden, …, classes]; each layer a → b holds 'W' (a × b) and 'b' (b zeros), plus: 'sage' 'V'
    (a × b, for the partners' mean); 'gin' 'V' (b × b) and 'c' (b), the second layer of its small network; 'gat' 'l' and
    'r' (heads × b/heads), the attention weights, zeros (every partner heard equally at the start). The last GAT layer has
    one head.
    🔬 Technical: Glorot uniform, U(−s, s), s = √(6/(a + b)), from default_rng(seed). Zero attention vectors are a safe start:
    their gradient depends on W, which is random.

    Hand-derived: sizes [3, 4, 2]: gcn has 3·4 + 4 + 4·2 + 2 = 26 weights; sage 26 + 12 + 8 = 46; gin 26 + (16 + 4) +
    (4 + 2) = 52; gat with 2 heads 26 + 2·4 + 2·2 = 38.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    rng = np.random.default_rng(seed)
    out = []
    for k, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        p = {"W": _glorot(rng, a, b), "b": np.zeros(b)}
        if kind == "sage":
            p["V"] = _glorot(rng, a, b)
        elif kind == "gin":
            p["V"], p["c"] = _glorot(rng, b, b), np.zeros(b)
        elif kind == "gat":
            h = heads if k < len(sizes) - 2 else 1
            if b % h:
                raise ValueError("hidden must be a multiple of heads")
            p["l"], p["r"] = np.zeros((h, b // h)), np.zeros((h, b // h))
        out.append(p)
    return out


def _mul(H, W):
    return W if H is None else H @ W


def _tmul(H, G):
    return G if H is None else H.T @ G


def _attend(P, Z, l, r, slope=0.2):
    """Attention of one head over the pattern P (CSR): (alpha per stored entry, the leaky ReLU's slope per entry)."""
    row = np.repeat(np.arange(P.shape[0]), np.diff(P.indptr))
    s = (Z @ l)[row] + (Z @ r)[P.indices]
    e = np.where(s > 0, s, slope * s)
    e = np.exp(e - np.maximum.reduceat(e, P.indptr[:-1])[row])
    return e / np.add.reduceat(e, P.indptr[:-1])[row], np.where(s > 0, 1.0, slope), row


def _layer(P, H, p, kind):
    """One layer before its ReLU: (output, cache)."""
    if kind == "gcn":
        return P @ _mul(H, p["W"]) + p["b"], {}
    if kind == "sage":
        PH = P if H is None else P @ H
        return _mul(H, p["W"]) + PH @ p["V"] + p["b"], {"PH": PH}
    if kind == "gin":
        S = _mul(H, p["W"])
        S = S + P @ S + p["b"]
        R = np.maximum(S, 0.0)
        return R @ p["V"] + p["c"], {"S": S, "R": R}
    Z, c, outs = _mul(H, p["W"]), [], []
    for h, z in enumerate(np.split(Z, len(p["l"]), axis=1)):
        a, sl, row = _attend(P, z, p["l"][h], p["r"][h])
        Al = sparse.csr_array((a, P.indices, P.indptr), shape=P.shape)
        c.append((z, Al, sl, row))
        outs.append(Al @ z)
    return np.hstack(outs) + p["b"], {"heads": c}


def _layer_back(P, H, p, kind, c, dO):
    """Gradients of one layer: (dict like p, dH or None when H is the identity)."""
    if kind == "gcn":
        D = P.T @ dO
        g = {"W": _tmul(H, D), "b": dO.sum(0)}
        return g, None if H is None else D @ p["W"].T
    if kind == "sage":
        g = {"W": _tmul(H, dO), "b": dO.sum(0), "V": c["PH"].T @ dO}
        return g, None if H is None else dO @ p["W"].T + P.T @ (dO @ p["V"].T)
    if kind == "gin":
        dS = (dO @ p["V"].T) * (c["S"] > 0)
        D = dS + P.T @ dS
        g = {"W": _tmul(H, D), "b": dS.sum(0), "V": c["R"].T @ dO, "c": dO.sum(0)}
        return g, None if H is None else D @ p["W"].T
    g, dZs = {"b": dO.sum(0), "l": np.zeros_like(p["l"]), "r": np.zeros_like(p["r"])}, []
    for h, (d, (z, Al, sl, row)) in enumerate(zip(np.split(dO, len(p["l"]), axis=1), c["heads"])):
        da = np.einsum("ij,ij->i", d[row], z[P.indices])
        de = Al.data * (da - np.add.reduceat(Al.data * da, P.indptr[:-1])[row]) * sl
        ri, cj = np.add.reduceat(de, P.indptr[:-1]), np.bincount(P.indices, de, minlength=len(z))
        g["l"][h], g["r"][h] = ri @ z, cj @ z
        dZs.append(Al.T @ d + np.outer(ri, p["l"][h]) + np.outer(cj, p["r"][h]))
    dZ = np.hstack(dZs)
    g["W"] = _tmul(H, dZ)
    return g, None if H is None else dZ @ p["W"].T


def _tables(A, kind, n_layers, mix):
    P = mixing(A, kind)
    if mix is None:
        return [P] * n_layers
    if kind != "gcn" or len(mix) != n_layers:
        raise ValueError("mix is for kind='gcn', one True/False per layer")
    eye = sparse.csr_array(sparse.eye_array(P.shape[0]))
    return [P if m else eye for m in mix]


def _run(Ps, X, params, kind, residual):
    H, trace = X, []
    for k, (P, p) in enumerate(zip(Ps, params)):
        O, c = _layer(P, H, p, kind)
        last = k == len(params) - 1
        N = O if last else np.maximum(O, 0.0)
        skip = residual and not last and H is not None and H.shape == N.shape
        if skip:
            N = N + H
        trace.append((H, O, c, skip))
        H = N
    return H, trace


def gnn_forward(A, X, params, kind: str = "gcn", residual: bool = False, mix=None) -> dict:
    """Run a message-passing network: every layer's numbers for every unit, and the attention weights if it is a GAT.

    🗣️ Plain: in each layer every unit collects its partners' numbers, combines them with its own, and turns the result
    into new numbers. After two layers a unit has heard from its partners' partners. The last layer's numbers are scores,
    one per answer (per hospital site, say); the highest is the guess.
    💻 Developer: H = X; for each layer: gcn O = P H W + b; sage O = H W + P H V + b; gin O = relu((H + P H) W + b) V + c;
    gat O = concat over heads of α z + b, z = H W split by head, α_ij = softmax over j in {i, partners of i} of
    leaky_relu(l·z_i + r·z_j, 0.2); then H = relu(O), + the old H if residual and the shapes match; the last layer stops
    at O. mix (gcn only) switches the mixing off layer by layer (False: P = I). Returns {'H': [each layer's output],
    'out', 'attention': [per layer, per head, an n × n CSR whose rows add up to 1]}. O((n + links)·width) per layer.
    🔬 Technical: h_i^{l+1} = φ(h_i^l, ⊕_{j ∈ N(i)} ψ(h_i^l, h_j^l)) with ⊕ unordered, so the outputs are permutation-
    equivariant: renumber the units and the rows are renumbered likewise. GIN here fixes ε = 0.

    Hand-derived: the path 0–1–2, X = (1, 0, 0)ᵀ, one layer with W = [[1]] and no intercept: gcn (1/2, 1/√6, 0); sage
    with V = [[1]] (1, 1/2, 0); gat with zero attention vectors (1/2, 1/3, 0); gin with V = [[1]] (1, 1, 0).
    """
    X = None if X is None else np.asarray(X, float)
    H, trace = _run(_tables(A, kind, len(params), mix), X, params, kind, residual)
    att = [[h[1] for h in t[2]["heads"]] for t in trace] if kind == "gat" else []
    return {"H": [t[0] for t in trace[1:]] + [H], "out": H, "attention": att}


def _log_softmax(O):
    O = O - O.max(1, keepdims=True)
    return O - np.log(np.exp(O).sum(1, keepdims=True))


def _loss_grad(Ps, X, y, train, params, kind, residual, l2):
    out, trace = _run(Ps, X, params, kind, residual)
    L = _log_softmax(out)
    loss = -float(L[train, y[train]].mean()) + 0.5 * l2 * float((params[0]["W"] ** 2).sum())
    d = np.zeros_like(out)
    d[train] = np.exp(L[train])
    d[train, y[train]] -= 1.0
    d /= len(train)
    grads = [None] * len(params)
    for k in range(len(params) - 1, -1, -1):
        H, O, c, skip = trace[k]
        dO = d if k == len(params) - 1 else d * (O > 0)
        grads[k], dH = _layer_back(Ps[k], H, params[k], kind, c, dO)
        if skip:
            dH = dH + d
        d = dH
    grads[0]["W"] = grads[0]["W"] + l2 * params[0]["W"]
    return loss, grads, L


def gnn_loss_grad(A, X, y, train, params, kind: str = "gcn", residual: bool = False, mix=None, l2: float = 0.0) -> dict:
    """The training loss of a message-passing network and its gradient in every weight.

    🗣️ Plain: the loss is the average surprise at the true answers of the units whose answer is known; the gradient says how
    each dial should turn to lessen it. Units with no known answer add nothing to the loss, but their links still carry
    numbers between the ones that do.
    💻 Developer: loss = mean over train of −log softmax(out)[i, y_i] + l2/2·‖W of the first layer‖²; reverse pass by hand,
    layer by layer. Returns {'loss', 'grads' (shaped like params)}. The cost is a small multiple of gnn_forward's.
    🔬 Technical: semi-supervised cross-entropy (Kipf and Welling 2017, Eq. 10), penalty on the first layer only as in their
    set-up; for GAT the gradient passes through the softmax, ∂L/∂e_ij = α_ij(g_ij − Σ_k α_ik g_ik), g_ij = ⟨∂L/∂o_i, z_j⟩.

    Hand-derived: one unit alone, x = 1, gcn, one layer, W = [[0, 0]], y = 0: loss = ln 2, dW = (−1/2, 1/2), db = (−1/2,
    1/2). For every kind the gradient equals central differences to 1e−6.
    """
    X = None if X is None else np.asarray(X, float)
    loss, grads, _ = _loss_grad(_tables(A, kind, len(params), mix), X, np.asarray(y), np.asarray(train), params, kind, residual, l2)
    return {"loss": loss, "grads": grads}


def gnn_fit(A, y, train, val=None, X=None, kind: str = "gcn", hidden: int = 16, layers: int = 2, heads: int = 1,
            epochs: int = 200, lr: float = 0.01, l2: float = 5e-4, residual: bool = False, mix=None,
            attention: bool = True, starts: int = 1, seed: int = SEED) -> dict:
    """Train a message-passing network to name every unit's class from the links and the classes known for a few units.

    🗣️ Plain: some units' answers are known. The network guesses all of them, is corrected on the known ones, and
    turns its dials a little, a few hundred times. The version kept is the one that did best on a second set of known units it was
    not corrected on.
    💻 Developer: sizes [f or n, hidden × (layers − 1), classes]; full-batch autoencoders.adam_step; after each step the
    validation loss is read, and the weights with the lowest are kept (val=None keeps the last). attention=False (gat) holds
    the attention vectors at zero: every unit averages itself and its partners. starts > 1 trains from seeds
    seed, seed + 1000, … and returns the run with the lowest validation loss (training loss if val=None). Returns {'params', 'out', 'pred', 'proba',
    'epoch' (steps taken when kept), 'loss' and 'val_loss' (at 0..epochs steps)}. O(epochs·layers·(n + links)·hidden).
    🔬 Technical: transductive learning: test units' links are in A, their labels are not in the loss. The objective is
    non-convex, so seeds give different fits; without batch normalisation a GIN start can die (every ReLU off, the loss stuck
    at that of the class shares), which is what several starts are for.
    Defaults (16 hidden, 200 steps, rate 0.01, l2 5·10⁻⁴ on the first layer) are
    Kipf and Welling's for citation networks, without their dropout.

    Hand-derived: two triangles joined by the link 2–3, units 0, 1 labelled 0 and 4, 5 labelled 1, X = None: gcn and sage
    name units 0–2 class 0 and 3–5 class 1; every kind names the four known units rightly with starts = 5.
    epochs = 0 returns the starting weights.
    """
    if starts > 1:
        runs = [gnn_fit(A, y, train, val, X, kind, hidden, layers, heads, epochs, lr, l2, residual, mix, attention, 1,
                        seed + 1000 * s) for s in range(starts)]
        return min(runs, key=lambda r: (r["loss"] if val is None else r["val_loss"])[r["epoch"]])
    y, train = np.asarray(y), np.asarray(train)
    X = None if X is None else np.asarray(X, float)
    n = len(y)
    sizes = [n if X is None else X.shape[1]] + [hidden] * (layers - 1) + [int(y[y >= 0].max()) + 1]
    params = gnn_init(sizes, kind, heads, seed)
    Ps = _tables(A, kind, layers, mix)
    names = [(k, q) for k, p in enumerate(params) for q in p if attention or q not in ("l", "r")]
    flat = [params[k][q] for k, q in names]
    state, loss, vloss, best, kept, at = {}, np.zeros(epochs + 1), np.full(epochs + 1, np.nan), np.inf, None, 0
    for e in range(epochs + 1):
        loss[e], grads, L = _loss_grad(Ps, X, y, train, params, kind, residual, l2)
        if val is not None:
            vloss[e] = -L[val, y[val]].mean()
        if val is None or vloss[e] < best or kept is None:
            best, at = vloss[e], e
            kept = [{q: a.copy() for q, a in p.items()} for p in params] if val is not None or e == epochs else 0
        if e < epochs:
            adam_step(flat, [grads[k][q] for k, q in names], state, lr=lr)
    out = _run(Ps, X, kept, kind, residual)[0]
    return {"params": kept, "out": out, "pred": out.argmax(1), "proba": np.exp(_log_softmax(out)), "epoch": at,
            "loss": loss, "val_loss": vloss}


def wl_colours(A, rounds: int | None = None, start=None) -> np.ndarray:
    """Weisfeiler–Leman colouring: colour units by their partners' colours, again and again, and see who is told apart.

    🗣️ Plain: everyone starts with the same badge. In each round a unit gets a new badge that records its old one and the
    full list of badges on its partners. Two units that still share a badge when nothing changes look the same to this
    test, and to any network that only passes messages along links.
    💻 Developer: c = start or zeros; repeat: key_i = (c_i, sorted(c_j for partners j)); c = rank of key_i among the sorted
    distinct keys; stop after `rounds`, or when the number of colours stops growing. Returns (rounds run + 1) × n; row 0 is
    the start. To compare two graphs, colour them side by side as one graph with no link between. O(rounds·links·log).
    🔬 Technical: 1-WL colour refinement. A message-passing network of L layers, started from features constant on the
    colour classes of row 0, gives equal outputs to units sharing a colour at round L (Xu et al. 2019); GCN's shares use the
    partners' link counts, a round of colouring in themselves, so its bound is round L + 1. A sum with an injective update can
    reach the bound. Equal colours do not prove two units (or graphs) equivalent.

    Hand-derived: the path 0–1–2–3 gives colours 0,0,0,0 → 0,1,1,0 and stops. Two triangles and a ring of six, side by side:
    every unit has the same colour for ever, though the graphs differ.
    """
    G = _graph(A)
    n = G.shape[0]
    c = np.zeros(n, int) if start is None else np.unique(np.asarray(start), return_inverse=True)[1].ravel()
    hist = [c]
    while rounds is None or len(hist) <= rounds:
        keys = [(int(c[i]), tuple(sorted(c[G.indices[G.indptr[i]:G.indptr[i + 1]]].tolist()))) for i in range(n)]
        rank = {k: r for r, k in enumerate(sorted(set(keys)))}
        new = np.array([rank[k] for k in keys])
        if rounds is None and len(rank) == c.max() + 1:
            break
        c = new
        hist.append(c)
    return np.array(hist)


def spread(A, H) -> float:
    """How far units still differ: the share of H's length left once the part that mixing cannot remove is taken out.

    🗣️ Plain: 1 means the units' numbers owe nothing to the pattern endless mixing leads to; 0 means they have
    reached it, and each unit's numbers say only how many links it has and which separate piece of the network it is in.
    💻 Developer: v_c = √d̃ on the units of connected piece c, scaled to length 1; spread = ‖H − Σ_c v_c v_cᵀH‖ / ‖H‖
    (Frobenius; 0 for H = 0). O((n + links) + n·f).
    🔬 Technical: the v_c span the eigenvalue-1 space of P = mixing(A, 'gcn'), so PᵏH tends to its projection there (Li, Han
    and Wu 2018, Theorem 1), at a rate set by the largest remaining |eigenvalue|. A ratio: insensitive to H's scale.

    Hand-derived: one link 0–1, H = (1, 0)ᵀ: v = (1, 1)/√2, the remainder is (1/2, −1/2), spread = 1/√2 = 0.707107; after one
    mixing (1/2, 1/2), spread 0.
    """
    G = _graph(A)
    H = np.asarray(H, float).reshape(G.shape[0], -1)
    root = np.sqrt(np.asarray(G.sum(1)).ravel() + 1.0)
    k, piece = connected_components(G, directed=False)
    V = sparse.csr_array((root / np.sqrt(np.bincount(piece, root ** 2))[piece], (np.arange(len(root)), piece)), shape=(len(root), k))
    size = np.linalg.norm(H)
    return float(np.linalg.norm(H - V @ (V.T @ H)) / size) if size > 0 else 0.0


def spread_labels(A, y, train, rounds: int = 200) -> np.ndarray:
    """Spread the known answers along the links: each unknown unit repeatedly takes the average of its partners' scores.

    🗣️ Plain: units whose site is known hold up a card. Every other unit writes down the average of what its partners show,
    again and again, while the known ones keep their cards unchanged. Nothing is trained.
    💻 Developer: F = 0, F[train] = one-hot(y); repeat: F = D⁻¹A F; F[train] = one-hot(y). Returns F, n × classes; a unit no
    known unit can reach keeps a row of zeros. O(rounds·links·classes).
    🔬 Technical: label propagation (Zhu, Ghahramani and Lafferty 2003): converges to the harmonic function, F_i = the chance
    that a random walk from i first meets a labelled unit of each class.

    Hand-derived: the path 0–1–2–3 with 0 labelled 0 and 3 labelled 1: F_1 = (2/3, 1/3), F_2 = (1/3, 2/3).
    """
    y, train = np.asarray(y), np.asarray(train)
    P = mixing(A, "sage")
    F = np.zeros((len(y), int(y.max()) + 1))
    F[train, y[train]] = 1.0
    known = F[train].copy()
    for _ in range(rounds):
        F = P @ F
        F[train] = known
    return F
