"""shared.methods.dyngraph — graphs that grow link by link and graphs with several kinds of unit, from scratch (module 20,
02 Dynamic & Heterogeneous, 20.02.01): a temporal graph network with one memory per unit (TGN, Rossi et al. 2020, the
form that reads its answer straight from the memory), trained by back-propagation through the whole stream; a Bayes
filter that does the same job with the links' chances known, the yardstick with nothing to train; tables of links and of
two-step meta-paths split by the type of the unit in the middle; and a relational graph layer with basis decomposition
(R-GCN, Schlichtkrull et al. 2018) that reads them.

Conventions. S networks of n units are run side by side. stream is S × T × 2: row t of network s names the two units the
t-th link joins, in order of arrival (two different units). known is S × n × C: a unit's class as a one-hot row if it is on
record, zeros if not. types is S × n × K, one-hot. A unit's memory is H numbers, zero before its first link.

What is left out of TGN: the gap between events (there is no clock here), link features, batches of events (each link is
processed alone, so no message is stale within a batch), the graph-attention embedding on top of the memory, and
self-supervised training on future links: here the memory is trained on the classes themselves."""
from __future__ import annotations

import numpy as np
from scipy import sparse

from .autoencoders import adam_step
from .recurrent import _sig

__all__ = ["tgn_init", "tgn_run", "tgn_loss_grad", "tgn_fit", "stream_filter", "path_tables", "rgcn_init", "rgcn_forward",
           "rgcn_loss_grad", "rgcn_fit"]

SEED = 42


def _glorot(rng, a, b):
    s = np.sqrt(6.0 / (a + b))
    return rng.uniform(-s, s, (a, b))


def _softmax(O):
    O = np.exp(O - O.max(-1, keepdims=True))
    return O / O.sum(-1, keepdims=True)


def tgn_init(n_types: int, n_classes: int, hidden: int = 16, seed: int = SEED) -> dict:
    """Starting weights of a temporal graph network whose memory is updated by a gated recurrent unit (GRU).

    🗣️ Plain: one small set of dials, shared by every unit, decides how a new link changes a unit's notes. Before training
    the dials are small random numbers.
    💻 Developer: message = [partner's memory (H), partner's class if known (C), partner's type (K)], length F = H + C + K.
    'W' (F × 3H), 'U' (H × 3H), 'b' (3H) in blocks z (update), r (reset), candidate; read-out 'V' (H × C), 'c' (C).
    🔬 Technical: Glorot uniform blocks from default_rng(seed), zero intercepts. The weight count does not depend on the number
    of units, so the network can be run on units and networks it never saw.

    Hand-derived: 2 types, 3 classes, H = 4: F = 9; 9·12 + 4·12 + 12 + 4·3 + 3 = 183 weights.
    """
    rng, F = np.random.default_rng(seed), hidden + n_classes + n_types
    return {"W": np.hstack([_glorot(rng, F, hidden) for _ in range(3)]), "U": np.hstack([_glorot(rng, hidden, hidden) for _ in range(3)]),
            "b": np.zeros(3 * hidden), "V": _glorot(rng, hidden, n_classes), "c": np.zeros(n_classes)}


def _forward(stream, known, types, p, memory, relay, keep):
    """All events in order: (state after each event at both ends, final memory, caches). Rows: S first ends, then S second."""
    S, T, _ = stream.shape
    d = p["U"].shape[0]
    M = np.zeros(known.shape[:2] + (d,))
    s = np.r_[np.arange(S), np.arange(S)]
    fixed = np.concatenate([known, types], 2)
    after, cache = np.zeros((T, 2 * S, d)), []
    for t in range(T):
        u = stream[:, t].T.ravel()
        own = M[s, u]
        v = np.r_[u[S:], u[:S]]
        partner = np.r_[own[S:], own[:S]] if relay and memory else np.zeros_like(own)
        if not memory:
            own = np.zeros_like(own)
        x = np.hstack([partner, fixed[s, v]])
        a = x @ p["W"] + p["b"]
        g = _sig(a[:, :2 * d] + own @ p["U"][:, :2 * d])
        z, r = g[:, :d], g[:, d:]
        q = np.tanh(a[:, 2 * d:] + (r * own) @ p["U"][:, 2 * d:])
        new = own + z * (q - own)
        M[s, u] = new
        after[t] = new
        if keep:
            cache.append((u, own, x, z, r, q))
    return after, M, cache


def _shape(stream, known, types):
    stream, known, types = np.asarray(stream), np.asarray(known, float), np.asarray(types, float)
    if stream.ndim == 2:
        return stream[None], known[None], types[None], True
    return stream, known, types, False


def tgn_run(stream, known, types, params, memory: bool = True, relay: bool = True) -> dict:
    """Run the network over a stream of links: every unit's memory changes only when a link reaches it.

    🗣️ Plain: each unit keeps a small notepad. When two units are linked, each reads the other's badge (its site if known, its
    type) and the other's notepad as it stood a moment before, then rewrites its own. Nobody else's notepad changes.
    💻 Developer: for each link (u, v): m_u = [M_v, known_v, type_v], m_v likewise from the old M_u; z, r = sigmoid(m W + M U +
    b); q = tanh(m W_q + (r·M) U_q + b_q); M ← M + z·(q − M); logits = M V + c. relay=False hides the partner's notepad;
    memory=False also wipes the unit's own, so that only the latest link is seen. Returns {'logits' (S × T × 2 × C, both
    ends just after each link), 'M' (S × n × H at the end), 'final' (S × n × C)}; 2-D inputs drop S. O(T·H·(H + C + K)) time.
    🔬 Technical: s_i(t) = GRU(m_i(t), s_i(t⁻)), Rossi et al. (2020), identity embedding. A state depends only on
    time-respecting paths into i: what a partner learns after its link with i never reaches i.

    Hand-derived: H = C = 2, W's candidate block reads partner's memory and class with weight 1, all else 0, so z = r = 1/2:
    links (1, 0), (2, 1), unit 0 known class 0: M_1 = tanh(1)/2 = 0.380797 in place 0; M_2 = tanh(0.380797)/2 = 0.181700.
    """
    stream, known, types, one = _shape(stream, known, types)
    after, M, _ = _forward(stream, known, types, params, memory, relay, False)
    S, T = stream.shape[:2]
    out = {"logits": (after @ params["V"] + params["c"]).reshape(T, 2, S, -1).transpose(2, 0, 1, 3), "M": M, "final": M @ params["V"] + params["c"]}
    return {k: v[0] for k, v in out.items()} if one else out


def tgn_loss_grad(stream, known, types, target, params, memory: bool = True, relay: bool = True) -> dict:
    """The average surprise at the true classes just after each link, and its gradient in every weight.

    🗣️ Plain: after every link the network says which class each end belongs to. The loss is its average surprise at the truth;
    the gradient says how to turn each dial to lessen it, counting the effect a note has on every later note it feeds.
    💻 Developer: target is S × T × 2 of class numbers, −1 where the end is not scored. One forward pass keeping each event's
    GRU cache, one backward pass over the events in reverse. Returns {'loss', 'grads'}. Memory O(S·T·H).
    🔬 Technical: exact back-propagation through the event graph, no truncation: the adjoint of a memory flows to the unit's
    own earlier state and, through the message, to its partner's.

    Hand-derived: all weights 0 and C = 5: loss = ln 5. The gradient equals central differences to 1e−6.
    """
    stream, known, types, one = _shape(stream, known, types)
    target = np.asarray(target)[None] if one else np.asarray(target)
    S, T, _ = stream.shape
    p, d = params, params["U"].shape[0]
    after, M, cache = _forward(stream, known, types, p, memory, relay, True)
    y = target.transpose(1, 2, 0).reshape(T, 2 * S)
    on = y >= 0
    P = _softmax(after @ p["V"] + p["c"])
    N = max(on.sum(), 1)
    ti, ri = np.nonzero(on)
    loss = -float(np.log(P[ti, ri, y[on]] + 1e-300).sum()) / N
    P[ti, ri, y[on]] -= 1.0
    P *= on[..., None] / N
    g = {k: np.zeros_like(v) for k, v in p.items()}
    g["V"], g["c"] = np.einsum("tri,trj->ij", after, P, optimize=True), P.sum((0, 1))
    dM_read = P @ p["V"].T
    s, G = np.r_[np.arange(S), np.arange(S)], np.zeros_like(M)
    Uz, Ur, Uq = p["U"][:, :d], p["U"][:, d:2 * d], p["U"][:, 2 * d:]
    for t in range(T - 1, -1, -1):
        u, own, x, z, r, q = cache[t]
        dn = G[s, u] + dM_read[t]
        dq = dn * z * (1 - q * q)
        dz = dn * (q - own) * z * (1 - z)
        back = dq @ Uq.T
        dr = back * own * r * (1 - r)
        da = np.hstack([dz, dr, dq])
        g["W"] += x.T @ da
        g["b"] += da.sum(0)
        g["U"][:, :2 * d] += own.T @ da[:, :2 * d]
        g["U"][:, 2 * d:] += (r * own).T @ dq
        if memory:
            do = dn * (1 - z) + back * r + dz @ Uz.T + dr @ Ur.T
            if relay:
                dp = da @ p["W"][:d].T
                do = do + np.r_[dp[S:], dp[:S]]
            G[s, u] = do
    return {"loss": loss, "grads": g}


def tgn_fit(stream, known, types, target, hidden: int = 16, epochs: int = 200, lr: float = 0.01, batch: int = 8,
            memory: bool = True, relay: bool = True, clip: float = 1.0, relabel: bool = True, seed: int = SEED) -> dict:
    """Train the temporal graph network on several recorded streams whose classes are known.

    🗣️ Plain: replay the old records link by link, ask for a class after every link, and turn the dials a little after each
    batch of networks. A class number means nothing outside its own network, so the numbers are reshuffled for each replay.
    💻 Developer: one step = `batch` networks drawn without replacement, their C classes renumbered at random (relabel), the
    whole stream's gradient scaled to length ≤ clip, then autoencoders.adam_step with the rate falling as a half cosine to
    0. epochs counts steps. Returns {'params', 'loss' (one per step)}.
    🔬 Technical: relabelling enforces, by augmentation, the invariance of the task to a permutation of the classes. The
    objective is non-convex; different seeds give different fits.

    Hand-derived: epochs = 0 returns tgn_init's weights; on 8 tiny streams the loss falls below ln C.
    """
    stream, known, types, _ = _shape(stream, known, types)
    target = np.asarray(target).reshape(stream.shape)
    C, rng = known.shape[2], np.random.default_rng(seed)
    p = tgn_init(types.shape[2], C, hidden, seed)
    names, state, loss = list(p), {}, np.zeros(epochs)
    for e in range(epochs):
        pick = rng.choice(len(stream), min(batch, len(stream)), replace=False)
        K, y = known[pick], target[pick]
        if relabel:
            perm = np.array([rng.permutation(C) for _ in pick])               # class c of network s becomes perm[s, c]
            y = np.where(y >= 0, perm[np.arange(len(pick))[:, None, None], np.maximum(y, 0)], -1)
            K = np.take_along_axis(K, np.argsort(perm, 1)[:, None, :], 2)
        o = tgn_loss_grad(stream[pick], K, types[pick], y, p, memory, relay)
        loss[e], size = o["loss"], np.sqrt(sum((v ** 2).sum() for v in o["grads"].values()))
        scale = min(1.0, clip / (size + 1e-12))
        adam_step([p[k] for k in names], [scale * o["grads"][k] for k in names], state, lr=lr * 0.5 * (1 + np.cos(np.pi * e / epochs)))
    return {"params": p, "loss": loss}


def stream_filter(stream, known, within: float = 0.75, move: float = 0.0, relay: bool = True) -> dict:
    """Bayes' rule on a stream of links, with nothing trained: each link multiplies a unit's odds by what its partner suggests.

    🗣️ Plain: a unit starts with every site equally likely. Each new partner is evidence for that partner's site, strong if the
    partner's site is known, weaker if it is itself a guess. With a chance of moving, old evidence fades a little each time.
    💻 Developer: B_u = known row, or 1/C each. For each link: q_v = B_v just before it; for an unknown u, B_u ← (1 − move)·B_u +
    move/C, then B_u ← B_u·(within·q_v + (1 − within)/C), rescaled to add to 1. relay=False lets only partners with a known
    class speak. Returns {'proba' (S × T × 2 × C), 'final' (S × n × C)}. O(T·C) per network.
    🔬 Technical: assumed-density filtering with independent marginals, P(link's classes agree) = within + (1 − within)/C. Not the
    exact posterior: evidence that travels round a cycle is counted twice, and later news about a partner is not sent back.

    Hand-derived: C = 5, within 0.75, one link to a known partner: 0.80 for its class, 0.05 for each other; a second unknown
    unit then linked to the first: 0.75·0.80 + 0.05 = 0.65.
    """
    stream, known, _, one = _shape(stream, known, known)
    S, T, _ = stream.shape
    n, C = known.shape[1:]
    rec = known.sum(2) > 0
    B = np.where(rec[..., None], known, 1.0 / C)
    s, out = np.r_[np.arange(S), np.arange(S)], np.zeros((T, 2 * S, C))
    for t in range(T):
        u = stream[:, t].T.ravel()
        own = B[s, u]
        v = np.r_[u[S:], u[:S]]
        q = np.r_[own[S:], own[:S]]
        if not relay:
            q = np.where(rec[s, v][:, None], q, 1.0 / C)
        new = ((1 - move) * own + move / C) * (within * q + (1 - within) / C)
        new = np.where(rec[s, u][:, None], own, new / new.sum(1, keepdims=True))
        B[s, u] = out[t] = new
    out = out.reshape(T, 2, S, C).transpose(2, 0, 1, 3)
    return {"proba": out[0], "final": B[0]} if one else {"proba": out, "final": B}


def path_tables(links, types, n_types: int, steps: int = 2, typed: bool = True) -> list:
    """Tables that lead from each unit to the units at the far end of a path, split by the type of unit passed on the way.

    🗣️ Plain: "units that share a radiology department with me" is a *meta-path*: unit, radiology, unit. This makes one table
    per kind of go-between, counting the go-betweens each pair of units shares.
    💻 Developer: links is m × 2, types n type numbers. A = the symmetric 0/1 table. steps = 1: A·D_k (partners of type k);
    steps = 2: A·D_k·A with its diagonal removed (no unit reaches itself), D_k = 1 on units of type k. typed=False returns one
    table, the sum over k. CSR; steps = 2 costs O(Σ degree²).
    🔬 Technical: A·D_k·A is the commuting matrix of the meta-path (any)–k–(any) (Sun et al. 2011), restricted to distinct ends.

    Hand-derived: links 0–2, 1–2, 1–3, types (0, 0, 1, 0): two steps through type 1 join 0 and 1, one path; through type 0
    they join 2 and 3 (via 1).
    """
    links, types = np.asarray(links), np.asarray(types)
    n = len(types)
    A = sparse.csr_array((np.ones(len(links)), (links[:, 0], links[:, 1])), shape=(n, n))
    A = sparse.csr_array(((A + A.T) > 0) * 1.0)
    out = []
    for k in range(n_types) if typed else [None]:
        D = sparse.diags_array(np.ones(n) if k is None else (types == k) * 1.0)
        P = sparse.csr_array(A @ D if steps == 1 else A @ D @ A)
        if steps == 2:
            P = sparse.csr_array(P - sparse.diags_array(P.diagonal()))
        P.eliminate_zeros()
        out.append(P)
    return out


def rgcn_init(n_relations: int, n_features: int, n_classes: int, hidden: int = 16, bases: int | None = None, seed: int = SEED) -> dict:
    """Starting weights of a relational graph layer: one weight table per kind of link, or mixtures of a few shared ones.

    🗣️ Plain: a translator for each kind of link would need many examples each. With *bases*, all kinds share a few
    translators, and each kind only learns how much of each to use; with one basis, only how loud it is.
    💻 Developer: bases None: 'W' (R × f × H); else 'B' (bases × f × H) and 'a' (R × bases), W_r = Σ_b a_rb B_b. Then 'b' (H),
    'V' (H × C), 'c' (C). a starts at 1 for one basis, else N(0, 1).
    🔬 Technical: Schlichtkrull et al. (2018), Eq. 3. Parameters R·f·H against bases·(f·H + R).

    Hand-derived: R = 6, f = 5, H = 16: 480 weights in W; with one basis 80 + 6 = 86.
    """
    rng = np.random.default_rng(seed)
    p = {"b": np.zeros(hidden), "V": _glorot(rng, hidden, n_classes), "c": np.zeros(n_classes)}
    if bases is None:
        p["W"] = np.array([_glorot(rng, n_features, hidden) for _ in range(n_relations)])
    else:
        p["B"] = np.array([_glorot(rng, n_features, hidden) for _ in range(bases)])
        p["a"] = np.ones((n_relations, 1)) if bases == 1 else rng.normal(size=(n_relations, bases))
    return p


def rgcn_forward(F, params) -> dict:
    """One relational layer and a read-out, from what each kind of link brings each unit.

    🗣️ Plain: each unit receives one parcel per kind of link, turns each with that kind's own translator, adds them up, and
    reads off a class.
    💻 Developer: F is R × N × f, F[r] = P_r X with P_r the r-th link table already divided by each unit's count. h = relu(Σ_r
    F[r] W_r + b); logits = h V + c. Returns {'H', 'out', 'W' (R × f × H)}. O(R·N·f·H).
    🔬 Technical: h_i = σ(Σ_r Σ_{j ∈ N_i^r} c_i⁻¹ W_r x_j + b), Schlichtkrull et al. (2018), Eq. 2, without the self-link: a
    unit whose class is an input may not read it. c_i the same for all r makes the type-blind layer the case W_r = W.

    Hand-derived: F = [[[1, 0]], [[0, 1]]], one basis B = [[1], [1]], a = (1, 3), b = 0, V = [[1, −1]], c = 0: h = 4, out (4, −4).
    """
    F = np.asarray(F, float)
    W = params["W"] if "W" in params else np.einsum("rb,bfh->rfh", params["a"], params["B"])
    O = np.einsum("rnf,rfh->nh", F, W, optimize=True) + params["b"]
    H = np.maximum(O, 0.0)
    return {"H": H, "out": H @ params["V"] + params["c"], "W": W, "O": O}


def rgcn_loss_grad(F, y, params, l2: float = 0.0) -> dict:
    """Average surprise at the true classes and its gradient in every weight of the relational layer.

    🗣️ Plain: how wrong the guesses are on units whose answer is known, and which way to turn each dial.
    💻 Developer: loss = mean −log softmax(out)[i, y_i] + l2/2·(squares of W, or of B and a). Returns {'loss', 'grads'}.
    🔬 Technical: with bases, ∂L/∂B_b = Σ_r a_rb ∂L/∂W_r and ∂L/∂a_rb = ⟨B_b, ∂L/∂W_r⟩.

    Hand-derived: V = 0, c = 0, C classes: loss = ln C. The gradient equals central differences to 1e−6.
    """
    F, y = np.asarray(F, float), np.asarray(y)
    o, N = rgcn_forward(F, params), len(y)
    P = _softmax(o["out"])
    loss = -float(np.log(P[np.arange(N), y] + 1e-300).mean())
    P[np.arange(N), y] -= 1.0
    P /= N
    dO = (P @ params["V"].T) * (o["O"] > 0)
    dW = np.einsum("rnf,nh->rfh", F, dO, optimize=True)
    g = {"b": dO.sum(0), "V": o["H"].T @ P, "c": P.sum(0)}
    if "W" in params:
        g["W"] = dW
    else:
        g["B"], g["a"] = np.einsum("rb,rfh->bfh", params["a"], dW), np.einsum("bfh,rfh->rb", params["B"], dW)
    for k in set(params) & {"W", "B", "a"}:
        loss += 0.5 * l2 * float((params[k] ** 2).sum())
        g[k] = g[k] + l2 * params[k]
    return {"loss": loss, "grads": g}


def rgcn_fit(F, y, bases: int | None = None, hidden: int = 16, epochs: int = 500, lr: float = 0.01, l2: float = 1e-4, seed: int = SEED) -> dict:
    """Train the relational layer on units whose class is known.

    🗣️ Plain: guess, compare with the truth, turn the dials a little, a few hundred times.
    💻 Developer: full-batch autoencoders.adam_step for `epochs` steps, last weights kept. Returns {'params', 'loss' (epochs + 1)}.
    🔬 Technical: non-convex (bilinear in B and a, and through the ReLU); the scale of a and B is set only by l2, so read ratios
    of a, not their size.

    Hand-derived: relation 0 carries the class and relation 1 noise: one basis learns |a_0| > |a_1|; epochs = 0 returns the start.
    """
    F, y = np.asarray(F, float), np.asarray(y)
    p = rgcn_init(F.shape[0], F.shape[2], int(y.max()) + 1, hidden, bases, seed)
    names, state, loss = list(p), {}, np.zeros(epochs + 1)
    for e in range(epochs + 1):
        o = rgcn_loss_grad(F, y, p, l2)
        loss[e] = o["loss"]
        if e < epochs:
            adam_step([p[k] for k in names], [o["grads"][k] for k in names], state, lr=lr)
    return {"params": p, "loss": loss}
