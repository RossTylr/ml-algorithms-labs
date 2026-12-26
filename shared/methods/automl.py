"""shared.methods.automl — searching for the model itself (module 26, Architecture Search, 26.02.01): a small space of
convolutional cells for lesion patches, every member of which can be trained; searching that space by evolution, by
mutating one starting design over and over, or at random (Real et al. 2019; in the spirit of AlphaEvolve's ablation,
Novikov et al. 2025); DARTS, which relaxes the choice of operation into weights learned by gradient alongside the
network's own (Liu, Simonyan and Yang 2019); and the greedy ensemble selection AutoML frameworks finish with
(Caruana et al. 2004, as used by auto-sklearn).

Conventions. X is patches × rows × columns (one channel), y is 0/1. A cell network is a stem (one linear 3 × 3
convolution, 1 → width channels), then `edges` edges in a chain, then σ(w · mean over positions of ReLU(h) + b). Each
edge holds every candidate operation of OPS: 'conv3' and 'conv5' (ReLU, then a same-padded 3 × 3 or 5 × 5 convolution,
width → width), 'pool3' (3 × 3 max-pool, stride 1, same size) and 'skip' (the identity). An edge's output is
Σ_o m_o · op_o(h), with m a row of the mixing weights: one-hot for a discrete architecture, softmax(α) in DARTS. An
architecture is a tuple of operation indices, one per edge.

Cost: one 3 × 3 convolution on n patches of H × W, C → C channels is O(n·H·W·C²·9) time and O(n·H·W·C·9) memory for
the unrolled windows (25 for 5 × 5); a discrete architecture computes one operation per edge, the DARTS supernet all
four, so a supernet step costs about the sum of its edges' conv3 and conv5 steps."""
from __future__ import annotations

import itertools

import numpy as np

from .architectures import _conv, _conv_back
from .autoencoders import adam_step

__all__ = ["arch_space", "softmax_rows", "cell_init", "cell_forward", "cell_predict_proba", "cell_loss_grad",
           "arch_fit", "darts_step", "darts_fit", "mutate", "evolution_search", "ensemble_selection"]

SEED = 42
OPS = ("conv3", "conv5", "pool3", "skip")


def _sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def arch_space(edges: int = 3, n_ops=len(OPS)) -> list[tuple]:
    """Every architecture in the space: one option chosen at each position.

    🗣️ Plain: a menu with one course per edge and four dishes per course; the space is every possible meal. A
    position can also be a training setting (two learning rates, say), so the meal includes how it is cooked.
    💻 Developer: n_ops an int (the same count at every one of `edges` positions) or a sequence of counts, one per
    position (then edges is ignored); itertools.product over the ranges, as a list of tuples in lexicographic order.
    Π counts items; O(that) time and memory.
    🔬 Technical: the discrete space A = O_1 × … × O_E with |A| = Π |O_e|; with equal counts, index i of the list is the
    base-|O| numeral of the tuple.

    Hand-derived: edges 2, n_ops 2 → [(0, 0), (0, 1), (1, 0), (1, 1)]; edges 3, n_ops 4 → 64 items, item 27 = (1, 2, 3);
    n_ops (4, 4, 4, 2) → 128 items, item 55 = (1, 2, 3, 1).
    """
    counts = [n_ops] * edges if np.isscalar(n_ops) else list(n_ops)
    return list(itertools.product(*(range(int(c)) for c in counts)))


def softmax_rows(alpha) -> np.ndarray:
    """Each row of architecture weights turned into mixing weights that are positive and add to one.

    🗣️ Plain: each edge has a score for every operation; the softmax turns the scores into shares of a whole, so a
    score one point higher earns e ≈ 2.7 times the share.
    💻 Developer: exp(α − row max) / row sum, row by row. O(edges·ops).
    🔬 Technical: m_eo = exp(α_eo) / Σ_o' exp(α_eo'); ∂m_eo/∂α_eo' = m_eo(1[o = o'] − m_eo'); invariant to adding a
    constant to a row.

    Hand-derived: (0, 0, 0, 0) → 0.25 each; (ln 3, 0) → (0.75, 0.25).
    """
    a = np.atleast_2d(np.asarray(alpha, float))
    e = np.exp(a - a.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def cell_init(edges: int = 3, width: int = 4, seed: int = SEED) -> dict:
    """A fresh supernet: the stem, every candidate operation's filters on every edge, and the output neuron.

    🗣️ Plain: one network that holds every design in the space at once: each edge carries all four candidate
    operations, each with its own random starting stencils. A single design uses only one of them per edge.
    💻 Developer: K0 (width, 1, 3, 3) and every edge's K3 (width, width, 3, 3), K5 (width, width, 5, 5) drawn
    N(0, 2/fan-in) (He et al. 2015), biases 0; w uniform on ±√(6/(width + 1)), b = 0. Draw order: K0, then per edge
    K3, K5; then w. default_rng(seed). O(weights).
    🔬 Technical: the pooling and identity operations have no weights; a discrete architecture's weights are the stem,
    the conv filters on its chosen edges, and the head. Same seed → same starting stencils for every architecture, so
    the architectures in one training seed are paired.

    Hand-derived: edges 3, width 4: stem 36 + 4; per edge conv3 144 + 4, conv5 400 + 4; head 4 + 1: 1,701 weights in
    all. Architecture (0, 3, 3) trains 36 + 4 + 148 + 5 = 193 of them.
    """
    rng = np.random.default_rng(seed)
    K0 = rng.normal(0, np.sqrt(2 / 9), (width, 1, 3, 3))
    K3, K5 = [], []
    for _ in range(edges):
        K3.append(rng.normal(0, np.sqrt(2 / (width * 9)), (width, width, 3, 3)))
        K5.append(rng.normal(0, np.sqrt(2 / (width * 25)), (width, width, 5, 5)))
    return {"K0": K0, "c0": np.zeros(width), "K3": K3, "c3": [np.zeros(width) for _ in K3], "K5": K5,
            "c5": [np.zeros(width) for _ in K5], "w": rng.uniform(-1, 1, width) * np.sqrt(6 / (width + 1)),
            "b": np.zeros(1)}


def _pool3(h):
    """3 × 3 max over each position's neighbourhood, stride 1, border padded with −∞: (n, H, W, C) → same, and argmax."""
    n, H, W, C = h.shape
    hp = np.pad(h, ((0, 0), (1, 1), (1, 1), (0, 0)), constant_values=-np.inf)
    V = np.lib.stride_tricks.sliding_window_view(hp, (3, 3), axis=(1, 2)).reshape(n, H, W, C, 9)
    idx = V.argmax(-1)
    return np.take_along_axis(V, idx[..., None], -1)[..., 0], idx


def _pool3_back(d, idx):
    n, H, W, C = d.shape
    dp = np.zeros((n, H + 2, W + 2, C))
    for k in range(9):
        a, b = divmod(k, 3)
        dp[:, a:a + H, b:b + W, :] += d * (idx == k)
    return dp[:, 1:H + 1, 1:W + 1, :]


def _mix(net, mix):
    return np.asarray(mix, float).reshape(len(net["K3"]), len(OPS))


def cell_forward(net, X, mix, everything: bool = False) -> dict:
    """Every edge's output for each patch under the given mixing weights, and the chance of a lesion.

    🗣️ Plain: the stem lays four stencils over the patch. Each edge then hands its input to every operation it is
    asked to use and adds up their answers, each scaled by its mixing weight; with a one-hot mix that is a single
    operation, so the network is one plain design. The output neuron reads the average of the positive parts.
    💻 Developer: h = conv3(X; K0) + c0; per edge e: a = max(h, 0); conv3 = conv(a; K3_e) + c3_e, conv5 likewise,
    pool3 = maxpool3(h), skip = h; h ← Σ_o mix[e, o]·op_o. Operations with mix 0 are skipped unless everything=True
    (DARTS needs them for the slope of α). maps = max(h, 0); g = mean over positions; z = g·w + b; p = σ(z).
    Returns {'cache', 'h', 'g', 'z', 'p'}. O(n·H·W·Σ computed operations' cost).
    🔬 Technical: f(x) = σ(wᵀ GAP(ReLU(h_E)) + b), h_e = Σ_o m_eo o(h_{e−1}), h_0 = K0 ⋆ x + c0 (Liu et al. 2019's
    mixed operation, on a chain rather than a DAG and without batch norm).

    Hand-derived: width 1, one edge, stem and K3 the identity stencil (centre 1), c3 = −0.25, K5 zero, w = 2, b = −1,
    patch [[0, 1], [1, 1]] and mix 0.25 each: conv3 = [[−0.25, 0.75], [0.75, 0.75]], conv5 = 0, pool3 = 1 everywhere,
    skip = the patch; h = [[0.1875, 0.6875], [0.6875, 0.6875]], g = 0.5625, z = 0.125, p = 0.531209.
    """
    m = _mix(net, mix)
    h = np.asarray(X, float)[..., None]
    h, P0 = _conv(h, net["K0"], net["c0"])
    cache = [(P0, (len(h), h.shape[1], h.shape[2], 1))]
    for e in range(len(net["K3"])):
        a = np.maximum(h, 0)
        out, keep = np.zeros_like(h), {"h": h}
        for o, name in enumerate(OPS):
            if m[e, o] == 0 and not everything:
                continue
            if name in ("conv3", "conv5"):
                Z, P = _conv(a, net["K" + name[-1]][e], net["c" + name[-1]][e])
                keep[name] = (Z, P)
            elif name == "pool3":
                Z, idx = _pool3(h)
                keep[name] = (Z, idx)
            else:
                Z = h
                keep[name] = (Z, None)
            out = out + m[e, o] * Z
        cache.append(keep)
        h = out
    g = np.maximum(h, 0).mean((1, 2))
    z = g @ net["w"] + net["b"][0]
    return {"cache": cache, "h": h, "g": g, "z": z, "p": _sigmoid(z)}


def cell_predict_proba(net, X, mix, batch: int = 1000) -> np.ndarray:
    """The network's chance of a lesion for each patch under the given mixing weights.

    🗣️ Plain: run each patch through the network and read the output neuron.
    💻 Developer: cell_forward(net, X, mix)['p'] in chunks of `batch` patches, shape (n,). Memory: one chunk.
    🔬 Technical: p = σ(z); AUC is the same on p as on z except where p rounds to 0 or 1.

    Hand-derived: the network of cell_forward gives [[0, 1], [1, 1]] the chance 0.531209.
    """
    X = np.asarray(X, float)
    return np.concatenate([cell_forward(net, X[i:i + batch], mix)["p"] for i in range(0, len(X), batch)])


def cell_loss_grad(net, X, y, mix, need_mix: bool = False) -> dict:
    """The log loss on a batch, its slope for every weight, and (if asked) its slope for every mixing weight.

    🗣️ Plain: score the chances against the answers and pass the blame back edge by edge. At each edge the blame is
    shared among the operations in proportion to their mixing weights; the slope for a mixing weight says how much the
    loss would fall if that operation's share grew a little.
    💻 Developer: δz = (p − y)/n; dw = gᵀδz, db = Σδz; δh = δz·w/positions·[h_E > 0]; per edge, last to first:
    dmix[e, o] = Σ δh ⊙ op_o; conv ops pass m·δh through conv_back, then [h > 0]; pool3 routes m·δh to each window's
    maximum; skip passes m·δh on. Returns {'loss', 'p', 'grads': {...same keys as the net}, 'dmix' (edges, ops) or
    None}. About twice the forward cost.
    🔬 Technical: L = −(1/n) Σ [y log p + (1 − y) log(1 − p)]; ∂L/∂m_eo = ⟨∂L/∂h_e, o(h_{e−1})⟩, exact (no
    approximation); for DARTS chain it with the softmax Jacobian. Not convex; ReLU's and the max's slopes are taken as
    0 or 1 at ties (the first maximum).

    Hand-derived: the network of cell_forward with y = 1: loss −ln 0.531209 = 0.632599, δz = −0.468791, dw =
    0.5625·δz = −0.263695; dmix = δz·w/4·Σ[h > 0]·op = (−0.234396 ×) (2.0, 0, 4.0, 3.0) =
    (−0.468791, 0, −0.937582, −0.703186).
    """
    y = np.asarray(y, float)
    m = _mix(net, mix)
    f = cell_forward(net, X, m, everything=need_mix)
    p, n = f["p"], len(y)
    q = np.clip(p, 1e-12, 1 - 1e-12)
    loss = -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    dz = (p - y) / n
    E = len(net["K3"])
    G = {"w": f["g"].T @ dz, "b": np.array([dz.sum()]), "K3": [np.zeros_like(k) for k in net["K3"]],
         "c3": [np.zeros_like(c) for c in net["c3"]], "K5": [np.zeros_like(k) for k in net["K5"]],
         "c5": [np.zeros_like(c) for c in net["c5"]]}
    dmix = np.zeros((E, len(OPS))) if need_mix else None
    H, W = f["h"].shape[1:3]
    dh = (dz[:, None] * net["w"])[:, None, None, :] / (H * W) * (f["h"] > 0)
    for e in range(E - 1, -1, -1):
        keep = f["cache"][e + 1]
        h_in = keep["h"]
        d_in = np.zeros_like(h_in)
        for o, name in enumerate(OPS):
            if name not in keep:
                continue
            Z, aux = keep[name]
            if need_mix:
                dmix[e, o] = np.sum(dh * Z)
            if m[e, o] == 0:
                continue
            d = m[e, o] * dh
            if name in ("conv3", "conv5"):
                s = name[-1]
                da, G["K" + s][e], G["c" + s][e] = _conv_back(d, aux, net["K" + s][e], h_in.shape)
                d_in += da * (h_in > 0)
            elif name == "pool3":
                d_in += _pool3_back(d, aux)
            else:
                d_in += d
        dh = d_in
    P0, s0 = f["cache"][0]
    _, G["K0"], G["c0"] = _conv_back(dh, P0, net["K0"], s0)
    return {"loss": loss, "p": p, "grads": G, "dmix": dmix}


def _params(net, arch=None):
    """The weight arrays training moves, in a fixed order: the stem, the conv filters an architecture uses, the head."""
    keys = [("K0", None), ("c0", None)]
    for e in range(len(net["K3"])):
        for s, o in (("3", 0), ("5", 1)):
            if arch is None or arch[e] == o:
                keys += [("K" + s, e), ("c" + s, e)]
    keys += [("w", None), ("b", None)]
    return keys


def _get(d, keys):
    return [d[k] if e is None else d[k][e] for k, e in keys]


def _copy(net):
    return {k: ([a.copy() for a in v] if isinstance(v, list) else v.copy()) for k, v in net.items()}


def _logloss(y, p):
    q = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def arch_fit(X, y, arch, width: int = 4, epochs: int = 12, batch: int = 32, lr: float = 0.01, X_val=None, y_val=None,
             seed: int = SEED) -> dict:
    """Train one discrete architecture from scratch by mini-batches with Adam; keep the epoch best on held-back patches.

    🗣️ Plain: build the one design the architecture names, start its stencils at random, and show it a few labelled
    patches at a time, nudging every weight to shrink its mistakes; one pass through all patches is an *epoch*. When
    patches are held back, the copy kept is the one that made the smallest mistakes on them.
    💻 Developer: net = cell_init(len(arch), width, seed); mix one-hot of arch; each epoch a permutation
    (default_rng(seed)); per batch cell_loss_grad, adam_step(lr) on the stem, the chosen conv filters and the head.
    After each epoch the log loss on all training patches and on X_val if given. Returns {'net' (lowest validation
    loss, or the last), 'arch', 'mix', 'loss' (epochs + 1,), 'val' or None, 'best'}. O(epochs·n·cost of one patch).
    🔬 Technical: Adam (Kingma and Ba 2015) at a constant rate; no convergence guarantee for this non-convex loss. The
    starting weights depend on seed and the space's shape, not on arch, so architectures under one seed are paired.

    Hand-derived: epochs 0 returns the starting network ('loss' of length 1, 'best' 0). Filters of unchosen operations
    never move. On 40 patches that are a bright centre pixel (lesion) or not, architecture (2, 3, 3) puts every patch on
    its side of ½ within 40 epochs.
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    arch = tuple(int(a) for a in arch)
    rng = np.random.default_rng(seed)
    net = cell_init(len(arch), width, seed)
    mix = np.eye(len(OPS))[list(arch)]
    keys, state = _params(net, arch), {}
    hist = [_logloss(y, cell_predict_proba(net, X, mix))]
    val = [_logloss(y_val, cell_predict_proba(net, X_val, mix))] if X_val is not None else None
    best, best_net = 0, _copy(net)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(X))
        for i in range(0, len(X), batch):
            idx = order[i:i + batch]
            g = cell_loss_grad(net, X[idx], y[idx], mix)["grads"]
            adam_step(_get(net, keys), _get(g, keys), state, lr)
        hist.append(_logloss(y, cell_predict_proba(net, X, mix)))
        if val is not None:
            val.append(_logloss(y_val, cell_predict_proba(net, X_val, mix)))
            if val[-1] < val[best]:
                best, best_net = epoch, _copy(net)
    if val is None:
        best, best_net = epochs, _copy(net)
    return {"net": best_net, "arch": arch, "mix": mix, "loss": np.array(hist), "val": None if val is None else
            np.array(val), "best": best}


def darts_step(net, alpha, Xt, yt, Xv, yv, state_w: dict, state_a: dict, lr_w: float = 0.01, lr_a: float = 0.003):
    """One first-order DARTS step: move the network's weights on training patches, then the architecture weights on
    validation patches, each by one Adam step.

    🗣️ Plain: every edge runs all four operations and blends them by shares. First the stencils learn a little from a
    batch of training patches, with the shares held; then the shares themselves move a little, judged on a batch of
    validation patches the stencils never learn from: an operation whose larger share would lower the mistakes there
    gains share.
    💻 Developer: m = softmax_rows(α); g = cell_loss_grad(net, Xt, yt, m)['grads'] → adam_step(all weights, lr_w);
    then d = cell_loss_grad(net, Xv, yv, softmax_rows(α), need_mix=True)['dmix'];
    dα = m ⊙ (d − rowsum(m ⊙ d)); adam_step([α], [dα], lr_a). Updates net and alpha in place; returns
    {'train_loss', 'val_loss', 'dalpha'}. Cost: two supernet passes with every operation computed.
    🔬 Technical: Liu et al. (2019) solve min_α L_val(w*(α), α) s.t. w*(α) = argmin_w L_train(w, α), alternating one
    step on each; this is their first-order approximation (w*(α) ≈ w, the ξ = 0 case), without weight decay on α.
    Adam's first step moves each α by lr_a·sign(dα) (to within its ε).

    Hand-derived: dα for a row m = (0.25, 0.25, 0.25, 0.25), d = (−0.468791, 0, −0.937582, −0.703186):
    mean d = −0.527389; dα = 0.25·(d − mean d) = (0.014650, 0.131847, −0.102548, −0.043949); the first Adam step
    with lr_a 0.003 moves α by (−0.003, −0.003, +0.003, +0.003).
    """
    m = softmax_rows(alpha)
    keys = _params(net)
    g = cell_loss_grad(net, Xt, yt, m)
    adam_step(_get(net, keys), _get(g["grads"], keys), state_w, lr_w)
    m = softmax_rows(alpha)
    r = cell_loss_grad(net, Xv, yv, m, need_mix=True)
    d = r["dmix"]
    da = m * (d - (m * d).sum(1, keepdims=True))
    adam_step([alpha], [da], state_a, lr_a)
    return {"train_loss": g["loss"], "val_loss": r["loss"], "dalpha": da}


def darts_fit(Xt, yt, Xv, yv, edges: int = 3, width: int = 4, epochs: int = 12, batch: int = 32, lr_w: float = 0.01,
              lr_a: float = 0.003, seed: int = SEED) -> dict:
    """Run first-order DARTS: train the supernet's weights and its architecture weights together; derive an architecture.

    🗣️ Plain: instead of training many designs one at a time, train one network that contains them all, with a share
    for every operation on every edge, and let the shares learn alongside the stencils. At the end each edge keeps the
    operation with the largest share; that is the design DARTS proposes.
    💻 Developer: net = cell_init(edges, width, seed), α = zeros (edges, ops); each epoch a permutation of the training
    patches and one of the validation patches (default_rng(seed)); per batch darts_step. Records softmax(α) after every
    epoch. Returns {'net', 'alpha', 'mix' (final shares), 'history' (epochs + 1, edges, ops), 'arch' (argmax per edge),
    'train_loss', 'val_loss' (per epoch means)}. O(epochs·(n_t + n_v)·supernet cost per patch).
    🔬 Technical: Liu et al. (2019), first order. The shares are not probabilities of anything, and argmax of α is a
    heuristic: nothing guarantees the derived discrete architecture is the best stand-alone one (Zela et al. 2020).
    The weights the supernet learns are shared by every architecture it contains.

    Hand-derived: epochs 0 returns α = 0, shares 0.25 each and arch (0, 0, 0) (argmax takes the first of ties).
    """
    Xt, yt, Xv, yv = (np.asarray(a, float) for a in (Xt, yt, Xv, yv))
    rng = np.random.default_rng(seed)
    net, alpha = cell_init(edges, width, seed), np.zeros((edges, len(OPS)))
    sw, sa = {}, {}
    hist, tl, vl = [softmax_rows(alpha)], [], []
    for _ in range(epochs):
        ot, ov = rng.permutation(len(Xt)), rng.permutation(len(Xv))
        steps = int(np.ceil(len(Xt) / batch))
        losses = []
        for s in range(steps):
            it = ot[s * batch:(s + 1) * batch]
            iv = ov[(s * batch) % len(Xv):(s * batch) % len(Xv) + batch]
            r = darts_step(net, alpha, Xt[it], yt[it], Xv[iv], yv[iv], sw, sa, lr_w, lr_a)
            losses.append((r["train_loss"], r["val_loss"]))
        tl.append(np.mean([a for a, _ in losses])); vl.append(np.mean([b for _, b in losses]))
        hist.append(softmax_rows(alpha))
    return {"net": net, "alpha": alpha, "mix": softmax_rows(alpha), "history": np.array(hist),
            "arch": tuple(int(i) for i in alpha.argmax(1)), "train_loss": np.array(tl), "val_loss": np.array(vl)}


def mutate(arch, n_ops, rng) -> tuple:
    """A child architecture: one position, drawn at random, switched to a different option drawn at random.

    🗣️ Plain: copy the parent design and change one choice on the menu, as one small edit to a program.
    💻 Developer: n_ops an int (every position) or a sequence of counts per position; e = rng.integers(len(arch));
    new option = rng.choice of that position's other options (a position with two options flips). O(positions).
    🔬 Technical: the mutation graph on A joins architectures at Hamming distance 1; an architecture has
    Σ_e (|O_e| − 1) neighbours, and any one is reached from any other in at most E mutations.

    Hand-derived: with default_rng(0), mutate((0, 0, 0), 4) changes exactly one edge to a non-zero operation;
    mutate((3, 3, 3, 1), (4, 4, 4, 2)) is one edit from its parent, and when it edits position 3 the result is 0.
    """
    a = list(arch)
    counts = [n_ops] * len(a) if np.isscalar(n_ops) else list(n_ops)
    e = int(rng.integers(len(a)))
    a[e] = int(rng.choice([o for o in range(int(counts[e])) if o != a[e]]))
    return tuple(a)


def evolution_search(score, start, n_ops, budget: int, mode: str = "evolution", population: int = 10,
                     sample: int = 3, space=None, seed: int = SEED) -> dict:
    """Search an architecture space with a fixed number of evaluations, by evolution, by mutating the start only, or at
    random.

    🗣️ Plain: a database of designs tried so far and their scores. *Evolution*: pick a few recent designs at random,
    take the best of those as the parent, make a one-edit child, score it, add it. *No evolution*: make every child by
    one edit to the starting design, so nothing learnt is built on. *Random*: draw each design from the whole space.
    The design kept is the one that scored best.
    💻 Developer: the first evaluation is `start` (for 'random' a draw from `space`). Each later one: 'evolution' —
    the last `population` evaluated form the pool; `sample` drawn from it without replacement (all if fewer), the best
    scored is the parent, child = mutate(parent); 'fixed' — child = mutate(start); 'random' — a uniform draw from space
    (with replacement). n_ops as in mutate. score(arch, rng) is called once per evaluation (it may be noisy); the
    first maximum wins ties. default_rng(seed).
    Returns {'archs', 'scores', 'best_so_far' (index of the best up to each step), 'pick'}. O(budget·(score + sample)).
    🔬 Technical: aging (regularised) evolution, Real et al. (2019): tournament selection of size `sample` from the
    `population` most recent members, so old members leave however well they scored. 'fixed' is AlphaEvolve's "no
    evolution" ablation (the initial program fed every time; Novikov et al. 2025). No arm is guaranteed to find the
    best member at any finite budget.

    Hand-derived: score = number of non-skip edges (no noise), start (3, 3, 3), budget 1 → pick (3, 3, 3) with score 0;
    'fixed' never evaluates an architecture more than one edit from the start.
    """
    rng = np.random.default_rng(seed)
    first = space[int(rng.integers(len(space)))] if mode == "random" else tuple(start)
    archs, scores = [first], [score(first, rng)]
    for _ in range(budget - 1):
        if mode == "evolution":
            pool = np.arange(max(0, len(archs) - population), len(archs))
            pick = rng.choice(pool, min(sample, len(pool)), replace=False)
            parent = archs[pick[np.argmax(np.asarray(scores)[pick])]]
            child = mutate(parent, n_ops, rng)
        elif mode == "fixed":
            child = mutate(start, n_ops, rng)
        elif mode == "random":
            child = space[int(rng.integers(len(space)))]
        else:
            raise ValueError("mode is 'evolution', 'fixed' or 'random'")
        archs.append(child); scores.append(score(child, rng))
    s = np.asarray(scores)
    best = np.array([int(np.argmax(s[:t + 1])) for t in range(len(s))])
    return {"archs": archs, "scores": s, "best_so_far": best, "pick": int(best[-1])}


def ensemble_selection(P, y, size: int = 25) -> dict:
    """Caruana's greedy ensemble selection: repeatedly add (with replacement) the model whose addition most lowers the
    averaged prediction's log loss on validation patients.

    🗣️ Plain: a panel of models, chosen one seat at a time: at each step, try seating each model and keep the one
    that makes the panel's averaged answer best on held-back patients. A good model can take several seats, so the
    panel's votes end up weighted.
    💻 Developer: P (n, models) of validation probabilities; start empty; each of `size` rounds add the model j
    minimising logloss(y, (S + P[:, j]) / (k + 1)), the first on ties. Returns {'counts' (models,), 'weights'
    (counts / size), 'loss' (size,) the log loss after each round, 'order'}. O(size·models·n).
    🔬 Technical: Caruana, Niculescu-Mizil, Crew and Ksikes (2004), forward selection with replacement, starting from
    the empty ensemble; auto-sklearn (Feurer et al. 2015) builds its final ensemble this way from the models its search
    evaluated. The weights are chosen on the same validation patients that score them, so the last loss is optimistic.

    Hand-derived: y = (1, 0), P columns (0.9, 0.2) and (0.6, 0.4); round 1 picks model 0 (log loss 0.164252 against
    0.510826); round 2 again picks model 0 (0.164252, against (0.75, 0.30) at 0.322179).
    """
    P, y = np.asarray(P, float), np.asarray(y, float)
    S, counts, loss, order = np.zeros(len(y)), np.zeros(P.shape[1], int), [], []
    for k in range(size):
        cand = [(_logloss(y, (S + P[:, j]) / (k + 1)), j) for j in range(P.shape[1])]
        best = min(cand, key=lambda t: (t[0], t[1]))
        j = best[1]
        S += P[:, j]; counts[j] += 1; loss.append(best[0]); order.append(j)
    return {"counts": counts, "weights": counts / size, "loss": np.array(loss), "order": order}
