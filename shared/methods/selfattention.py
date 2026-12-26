"""shared.methods.selfattention — self-attention from scratch in NumPy (module 18, Transformers, 18.01.01): scaled dot-product
attention, sinusoidal positions, and the encoder half of Figure 1 of Vaswani et al. (2017) with one label read at one word.

Conventions. X is notes × words of integer codes, 0 padding (at either end), 1..V a word (shared.methods.attention.encode_words).
Positions count from 0 at a note's first real word. A network is a dict: 'heads', 'blocks', 'scale' (divide by √d_k or not),
'position' ('sinusoidal' | 'learned' | 'none') and 'p', the weights: E (V + 1, H) embeddings, P (length, H) learned positions; per
block Q/K/V/A{b} (H, H), m{b}, c{b} (first norm), F{b} (H, F), f{b}, D{b} (F, H), g{b}, n{b}, k{b} (second norm); O, o the output layer.
Blocks are post-norm as in the paper: h ← norm(h + attention(h)), h ← norm(h + feed-forward(h)). No dropout, no label smoothing.

Cost: n notes of T words, O(n·(T²·H + T·H²)) per block; the attention tables take O(n·heads·T²) memory."""
from __future__ import annotations

import numpy as np

from .autoencoders import adam_step
from .convseq import _norm, _norm_back

__all__ = ["scaled_attention", "sinusoid", "encoder_init", "encoder_forward", "encoder_predict", "encoder_loss_grad", "encoder_fit"]

SEED = 42
POSITIONS = ("sinusoidal", "learned", "none")


def scaled_attention(Q, K, V, scale: bool = True, mask=None) -> dict:
    """Every query marks every key, the marks become shares, and each query takes away a blend of the values.

    🗣️ Plain: each word asks a question; every word holds up a label; the better a label fits the question, the larger the
    share of that word's content goes into the blend the asker takes away.
    💻 Developer: Q (..., t, d), K (..., T, d), V (..., T, d_v); e = Q Kᵀ (/ √d if scale); mask broadcastable to (..., t, T), False =
    may not be read (at least one True per row); alpha = softmax(e) over the last axis; out = alpha V. Returns {'e', 'alpha',
    'out'}. O(t·T·d) time, O(t·T) memory.
    🔬 Technical: Attention(Q, K, V) = softmax(QKᵀ/√d_k)V. If the components of q and k are independent, mean 0, variance 1,
    then Var(q·k) = d_k, so the division keeps the scores' variance at 1 whatever the width.

    Hand-derived: q = (ln 3, 0, 0, 0)·2, keys (1, 0, 0, 0) and (0, 0, 0, 0), values 10 and 2: scores 2·ln 3 and 0. Divided by √4 = 2
    they are ln 3 and 0: shares ¾, ¼, blend 8. Undivided the shares are 9/10, 1/10, blend 9.2.
    """
    Q, K, V = np.asarray(Q), np.asarray(K), np.asarray(V)
    e = Q @ np.swapaxes(K, -1, -2)
    if scale:
        e = e / np.sqrt(Q.shape[-1]).astype(e.dtype)
    q = e if mask is None else np.where(mask, e, -np.inf)
    a = np.exp(q - q.max(-1, keepdims=True))
    a /= a.sum(-1, keepdims=True)
    return {"e": e, "alpha": a, "out": a @ V}


def sinusoid(length: int, d: int, base: float = 10000.0):
    """The paper's fixed position labels: waves of many lengths, read off at each place.

    🗣️ Plain: a set of clock hands turning at different speeds. The first turns quickly, the last hardly at all; together their
    readings tell every place in the note apart.
    💻 Developer: (length, d) floats, d even; columns 2i and 2i + 1 are sin and cos of pos / base^(2i/d). O(length·d).
    🔬 Technical: for a fixed offset k, PE(pos + k) is a rotation of PE(pos), the same for every pos, so an offset is a linear map.

    Hand-derived: base 10000, d = 4: position 0 is (0, 1, 0, 1); position 1 is (sin 1, cos 1, sin 0.01, cos 0.01) =
    (0.841471, 0.540302, 0.010000, 0.999950).
    """
    if d % 2:
        raise ValueError("d must be even")
    angle = np.arange(length)[:, None] / base ** (np.arange(0, d, 2) / d)
    out = np.zeros((length, d))
    out[:, 0::2], out[:, 1::2] = np.sin(angle), np.cos(angle)
    return out


def encoder_init(vocab: int, classes: int, hidden: int = 32, heads: int = 2, blocks: int = 2, position: str = "sinusoidal",
                 scale: bool = True, length: int = 64, ffn: int | None = None, seed: int = SEED, dtype=float) -> dict:
    """A fresh small encoder, before any learning.

    🗣️ Plain: a list of numbers for every word, a label for every place, and small random rules for asking, labelling and
    blending.
    💻 Developer: E ~ N(0, 1) (the paper's N(0, 1/H) times √H); learned P ~ N(0, 1/2) (the sinusoids' mean square); the other
    weight tables Glorot-uniform; norms 1 and 0; ffn = 2·hidden unless given. Same seed, same E and tables whatever the position
    or scale. length bounds the positions a learned table holds.
    🔬 Technical: 'none' gives a permutation-equivariant stack: reordering the words reorders the outputs and nothing else.

    Hand-derived: vocab 5, 3 classes, hidden 2, one head, one block, ffn 4: E 12, Q K V A 16, norms 8, F f D g 8 + 4 + 8 + 2 = 22,
    O o 9: 67 weights; learned positions with length 7 add 14.
    """
    if position not in POSITIONS:
        raise ValueError(f"unknown position {position!r}")
    if hidden % heads:
        raise ValueError("hidden must be a multiple of heads")
    rng, H, F = np.random.default_rng(seed), hidden, ffn or 2 * hidden
    u = lambda a, b: (rng.uniform(-1, 1, (a, b)) * np.sqrt(6 / (a + b))).astype(dtype)
    one, zero = (lambda n: np.ones(n, dtype)), (lambda n: np.zeros(n, dtype))
    p = {"E": rng.normal(size=(vocab + 1, H)).astype(dtype)}
    for b in range(blocks):
        p |= {**{f"{q}{b}": u(H, H) for q in "QKVA"}, f"m{b}": one(H), f"c{b}": zero(H), f"F{b}": u(H, F), f"f{b}": zero(F),
              f"D{b}": u(F, H), f"g{b}": zero(H), f"n{b}": one(H), f"k{b}": zero(H)}
    p |= {"O": u(H, classes), "o": zero(classes)}
    if position == "learned":
        p["P"] = (np.sqrt(0.5) * np.random.default_rng(seed + 1).normal(size=(length, H))).astype(dtype)
    return {"heads": heads, "blocks": blocks, "scale": scale, "position": position, "p": p}


def _place(X, start):
    """Each word's position: 0 at the note's first real word, plus start (a number, or one per note)."""
    return np.maximum((X > 0).cumsum(1) - 1, 0) + np.reshape(start, (-1, 1))


def encoder_forward(net, X, read, start=0, block=None) -> dict:
    """Read each note with the small encoder and give a chance for every label, taken from one word.

    🗣️ Plain: every word looks at all the others and takes away a blend, twice over; then one chosen word says which label it
    now points to. Words can be forbidden from looking at others, to see whether the answer depended on it.
    💻 Developer: X (n, T), read (n,) column of the word read out; start shifts every position; block (n, T, T), True = word t may
    not read word j, in every block and head. Returns {'z' (n, classes), 'p', 'alpha' (list, one (n, heads, T, T) per block; rows of
    padding are not meaningful), 'H' last states, 'cache'}.
    🔬 Technical: h ← LN(h + Concat(head_1..head_h) A), head_i = softmax(Q_i K_iᵀ/√d_k) V_i; h ← LN(h + ReLU(hF + f)D + g);
    z = h_read O + o. Padding is masked out of the keys.

    Hand-derived: with A = D = 0 and position 'none' the word read out keeps only its own embedding, so z is the same whatever the
    other words are.
    """
    X, p, k = np.asarray(X), net["p"], net["heads"]
    n, T = X.shape
    h = p["E"][X]
    pos = _place(X, start)
    if net["position"] == "learned":
        h = h + p["P"][pos]
    elif net["position"] == "sinusoidal":
        h = h + sinusoid(int(pos.max()) + 1, h.shape[-1]).astype(h.dtype)[pos]
    H, mask = h.shape[-1], (X > 0)[:, None, None, :]
    if block is not None:
        mask = mask & ~np.asarray(block)[:, None]
    split = lambda a: a.reshape(n, T, k, H // k).transpose(0, 2, 1, 3)
    runs = []
    for b in range(net["blocks"]):
        q, key, v = (split(h @ p[f"{c}{b}"]) for c in "QKV")
        att = scaled_attention(q, key, v, net["scale"], mask)
        r = att["out"].transpose(0, 2, 1, 3).reshape(n, T, H)
        w, cw = _norm(h + r @ p[f"A{b}"], p[f"m{b}"], p[f"c{b}"])
        g = np.maximum(w @ p[f"F{b}"] + p[f"f{b}"], 0)
        new, cn = _norm(w + g @ p[f"D{b}"] + p[f"g{b}"], p[f"n{b}"], p[f"k{b}"])
        runs.append((h, q, key, v, att["alpha"], r, w, cw, g, cn))
        h = new
    z = h[np.arange(n), read] @ p["O"] + p["o"]
    e = np.exp(z - z.max(1, keepdims=True))
    return {"z": z, "p": e / e.sum(1, keepdims=True), "alpha": [r[4] for r in runs], "H": h, "cache": (runs, pos)}


def encoder_predict(net, X, read, start=0, block=None, batch: int = 500):
    """The chance of every label for each note, in batches.

    🗣️ Plain: read the notes a few hundred at a time and hand back the chances.
    💻 Developer: (n, classes) float64; start a number or (n,); block (n, T, T) or None.
    🔬 Technical: softmax outputs of encoder_forward.

    Hand-derived: equal to encoder_forward's 'p' whatever the batch; each row adds up to 1.
    """
    start = np.broadcast_to(start, len(X))
    return np.concatenate([encoder_forward(net, X[i:i + batch], read[i:i + batch], start[i:i + batch],
                                           None if block is None else block[i:i + batch])["p"] for i in range(0, len(X), batch)]).astype(float)


def encoder_loss_grad(net, X, read, y, start=0) -> dict:
    """The log loss on a batch of notes and its slope for every weight.

    🗣️ Plain: how surprised the network was by the right labels, and which way to nudge each number.
    💻 Developer: y (n,) class numbers. Returns {'loss', 'p', 'grads' (keys of net['p'])}. About three forward passes.
    🔬 Technical: reverse mode; for the softmax dS = α ⊙ (dα − Σ_j α_j dα_j), times 1/√d_k when scaled, so with large scores,
    where α is near 0 or 1, the slope reaching Q and K is near 0.

    Hand-derived: with O = 0 and o = 0 the loss is ln(classes) and the slope in o_c is 1/classes − the share of notes labelled c.
    """
    X, p, k, G = np.asarray(X), net["p"], net["heads"], {}
    out, n = encoder_forward(net, X, read, start), len(X)
    runs, pos = out["cache"]
    loss = float(-np.mean(np.log(np.maximum(out["p"][np.arange(n), y], 1e-30))))
    d = out["p"].copy()
    d[np.arange(n), y] -= 1
    d /= n
    flat = lambda A: A.reshape(-1, A.shape[-1])
    dh = np.zeros_like(out["H"])
    G["O"], G["o"] = out["H"][np.arange(n), read].T @ d, d.sum(0)
    dh[np.arange(n), read] = d @ p["O"].T
    T, H = dh.shape[1:]
    join = lambda A: A.transpose(0, 2, 1, 3).reshape(n, T, H)
    for b in range(net["blocks"] - 1, -1, -1):
        h, q, key, v, a, r, w, cw, g, cn = runs[b]
        ds, G[f"n{b}"], G[f"k{b}"] = _norm_back(dh, p[f"n{b}"], cn)
        G[f"D{b}"], G[f"g{b}"] = flat(g).T @ flat(ds), ds.sum((0, 1))
        dg = (ds @ p[f"D{b}"].T) * (g > 0)
        G[f"F{b}"], G[f"f{b}"] = flat(w).T @ flat(dg), dg.sum((0, 1))
        ds, G[f"m{b}"], G[f"c{b}"] = _norm_back(ds + dg @ p[f"F{b}"].T, p[f"m{b}"], cw)
        G[f"A{b}"] = flat(r).T @ flat(ds)
        dr = (ds @ p[f"A{b}"].T).reshape(n, T, k, H // k).transpose(0, 2, 1, 3)
        da = dr @ v.transpose(0, 1, 3, 2)
        de = a * (da - (a * da).sum(-1, keepdims=True))
        if net["scale"]:
            de = de / np.sqrt(H // k).astype(de.dtype)
        parts = {"Q": join(de @ key), "K": join(de.transpose(0, 1, 3, 2) @ q), "V": join(a.transpose(0, 1, 3, 2) @ dr)}
        dh = ds
        for c, dc in parts.items():
            G[f"{c}{b}"] = flat(h).T @ flat(dc)
            dh = dh + dc @ p[f"{c}{b}"].T
    G["E"] = np.zeros_like(p["E"])
    np.add.at(G["E"], X, dh)
    if net["position"] == "learned":
        G["P"] = np.zeros_like(p["P"])
        np.add.at(G["P"], pos, dh)
    return {"loss": loss, "p": out["p"], "grads": G}


def encoder_fit(net, X, read, y, X_val, read_val, y_val, epochs: int = 15, batch: int = 64, lr: float = 0.003, clip: float = 1.0,
                shift: int = 0, seed: int = SEED) -> dict:
    """Train the encoder by mini-batches with Adam, keeping the epoch that did best on held-back notes.

    🗣️ Plain: show it labelled notes a handful at a time, nudge the numbers to shrink its surprise, and keep the version that did
    best on notes held back. Nobody tells it which word should look at which.
    💻 Developer: per epoch a permutation from default_rng(seed); per batch the slopes × min(1, clip/‖g‖), then adam_step, the
    step falling along a half cosine from lr to 0. shift > 0 starts each training note at a random position 0..shift. Returns
    {'net' (lowest held-back loss, the start included), 'loss' (epochs,), 'val' (epochs + 1,), 'best'}; the net passed in is unchanged.
    🔬 Technical: minimises the mean cross-entropy of the labels; no term constrains α. Not convex; no convergence guarantee.
    The kept epoch is chosen on the held-back loss, which is therefore optimistic.

    Hand-derived: epochs = 0 returns the start with best 0. On six-word notes labelled by the word that follows a cue word, two
    blocks with sinusoids reach a held-back loss below 0.1.
    """
    net = dict(net, p={k: v.copy() for k, v in net["p"].items()})
    names, state, rng = list(net["p"]), {}, np.random.default_rng(seed)
    params, steps, i = [net["p"][k] for k in names], max(epochs * int(np.ceil(len(X) / batch)), 1), 0

    def held():
        q = encoder_predict(net, X_val, read_val)
        return float(-np.mean(np.log(np.maximum(q[np.arange(len(y_val)), y_val], 1e-30))))
    val, loss, best, kept = [held()], [], 0, {k: v.copy() for k, v in net["p"].items()}
    for epoch in range(1, epochs + 1):
        order, ls = rng.permutation(len(X)), []
        for j in range(0, len(X), batch):
            idx = order[j:j + batch]
            start = rng.integers(0, shift + 1, len(idx)) if shift else 0
            out = encoder_loss_grad(net, X[idx], read[idx], y[idx], start)
            g = out["grads"]
            size = np.sqrt(sum(float((a * a).sum()) for a in g.values()))
            adam_step(params, [g[k] * min(1.0, clip / (size + 1e-12)) for k in names], state, 0.5 * lr * (1 + np.cos(np.pi * i / steps)))
            ls.append(out["loss"]); i += 1
        loss.append(np.mean(ls)); val.append(held())
        if val[-1] < val[best]:
            best, kept = epoch, {k: v.copy() for k, v in net["p"].items()}
    return {"net": dict(net, p=kept), "loss": np.array(loss), "val": np.array(val), "best": best}
