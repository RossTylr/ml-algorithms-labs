"""shared.methods.transformers — the three transformer architectures from scratch in NumPy (module 18, Transformers, 18.02.01):
encoder, decoder and encoder–decoder, one network with a different mask and, for the third, a second stack to read from.

Conventions. X is notes × words of integer codes, 0 = padding, always at the end; 1..V a word. Y has X's shape: the code (1..out) to be
predicted at each word, 0 = nothing asked there. S (n, Ts) is the source an encoder–decoder reads, coded and padded the same way. A
network is a dict: 'kind' ('encoder' | 'decoder' | 'encdec'), 'heads', 'blocks', 'causal' (words may not read later words) and 'p', the
weights: E, S embeddings; stack 'd' (the words) and stack 'e' (the source), block b: Q K V A m c (self-attention and its norm), Qx Kx Vx
Ax mx cx (reading the source; 'encdec' only), F f D g n k (the small layer and its norm); the stack's last norm M, C; O, o the output.
Blocks are pre-norm (the GPT-2 order): h ← h + attention(norm(h)), h ← h + small(norm(h)), and a last norm. Places are sinusoids.
No dropout, no weight decay, no tied embeddings.

Cost: n notes of T words, O(n·blocks·(T²·H + T·H²)); an encoder–decoder adds the source stack and O(n·blocks·T·Ts·H)."""
from __future__ import annotations

import numpy as np

from .autoencoders import adam_step
from .convseq import _norm, _norm_back
from .selfattention import scaled_attention, sinusoid

__all__ = ["reading_mask", "shift_right", "transformer_init", "body_weights", "transformer_forward", "transformer_word_loss",
           "transformer_loss_grad", "transformer_fit", "transformer_write"]

SEED = 42
KINDS = ("encoder", "decoder", "encdec")


def reading_mask(keys, asking: int, causal: bool = False):
    """Which word may read which: never a blank and, in a decoder, never a word further on.

    🗣️ Plain: a sheet of card over the note. An encoder has no card; a decoder slides it so only the words so far can be seen.
    💻 Developer: keys (n, T) codes, 0 = padding; returns bool (n, 1, asking, T), True = may read. O(n·asking·T).
    🔬 Technical: M_tj = 1[x_j ≠ 0]·1[j ≤ t if causal]. Added to the scores as log M, so a forbidden word has share exactly 0.

    Hand-derived: keys (5, 6, 0): causal rows (1, 0, 0), (1, 1, 0), (1, 1, 0); not causal, every row (1, 1, 0).
    """
    may = (np.asarray(keys) > 0)[:, None, None, :]
    order = np.tril(np.ones((asking, may.shape[-1]), bool)) if causal else np.ones((asking, may.shape[-1]), bool)
    return may & order


def shift_right(words, start: int):
    """The question and the answer for next-word learning: each word is asked to name the one after it.

    🗣️ Plain: slide the note along by one, so that under each word stands the word that came next.
    💻 Developer: words (n, T) codes padded at the end; returns (X, Y), both (n, T): X = start then all but the last, Y = words.
    🔬 Technical: teacher forcing: x_t = y_{t−1}, the true word and not the network's own guess.

    Hand-derived: words (7, 8, 0) with start 9: X = (9, 7, 8), whose last entry asks nothing, so it is blanked: (9, 7, 0); Y = (7, 8, 0).
    """
    Y = np.asarray(words)
    X = np.concatenate([np.full((len(Y), 1), start, Y.dtype), Y[:, :-1]], 1)
    return np.where(Y > 0, X, 0), Y


def transformer_init(vocab: int, out: int, kind: str = "decoder", hidden: int = 32, heads: int = 2, blocks: int = 2, source: int = 0,
                     causal: bool | None = None, seed: int = SEED, dtype=np.float32) -> dict:
    """A fresh small transformer of one of the three kinds, before any learning.

    🗣️ Plain: random starting numbers for every word and every rule. The kind decides who may look at what.
    💻 Developer: E, S ~ N(0, 1); weight tables Glorot-uniform, those that write into the running state (A, Ax, D) divided by
    √(2·blocks); norms 1 and 0; small layer 4·hidden wide. causal defaults to True except for 'encoder'; pass False to a decoder to
    see it cheat. source = number of source codes ('encdec' only).
    🔬 Technical: encoder and decoder have the same weights and differ only in the mask; 'encdec' adds the source stack and, in each
    decoder block, attention with queries from the words and keys and values from the source.

    Hand-derived: vocab 5, out 5, hidden 2, one head, one block, decoder: E 12; Q K V A 16, norm 4; F f D g 16 + 8 + 16 + 2 = 42,
    norm 4; last norm 4; O, o 15: 97 weights.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    if hidden % heads or hidden % 2:
        raise ValueError("hidden must be even and a multiple of heads")
    if (kind == "encdec") != bool(source):
        raise ValueError("source is the number of source codes: for 'encdec', and only for it")
    rng, H = np.random.default_rng(seed), hidden
    u = lambda a, b, s=1.0: (rng.uniform(-1, 1, (a, b)) * np.sqrt(6 / (a + b)) * s).astype(dtype)
    one, zero, s = (lambda n: np.ones(n, dtype)), (lambda n: np.zeros(n, dtype)), 1 / np.sqrt(2 * blocks)
    p = {"E": rng.normal(size=(vocab + 1, H)).astype(dtype)}
    for st in ("d", "e")[:1 + (kind == "encdec")]:
        for b in range(blocks):
            for x in ("", "x")[:1 + (kind == "encdec" and st == "d")]:
                p |= {**{f"{st}{b}{q}{x}": u(H, H, s if q == "A" else 1.0) for q in "QKVA"}, f"{st}{b}m{x}": one(H), f"{st}{b}c{x}": zero(H)}
            p |= {f"{st}{b}F": u(H, 4 * H), f"{st}{b}f": zero(4 * H), f"{st}{b}D": u(4 * H, H, s), f"{st}{b}g": zero(H),
                  f"{st}{b}n": one(H), f"{st}{b}k": zero(H)}
        p |= {f"{st}M": one(H), f"{st}C": zero(H)}
    if kind == "encdec":
        p["S"] = rng.normal(size=(source + 1, H)).astype(dtype)
    p |= {"O": u(H, out), "o": zero(out)}
    return {"kind": kind, "heads": heads, "blocks": blocks, "causal": kind != "encoder" if causal is None else causal, "p": p}


def body_weights(net) -> int:
    """How many numbers the network learns outside its word lists: the N of the scaling plots.

    🗣️ Plain: the size of the machinery, not counting the dictionary at the way in and the way out.
    💻 Developer: sum of sizes of net['p'] without E, S, O, o.
    🔬 Technical: Kaplan et al. (2020) leave out the vocabulary and position embeddings; here the output table is left out as well. Leading
    term 12·blocks·H² for an encoder or decoder.

    Hand-derived: the 97-weight decoder of transformer_init has E 12 and O, o 15, leaving 70.
    """
    return int(sum(v.size for k, v in net["p"].items() if k not in ("E", "S", "O", "o")))


def _split(a, k):
    return a.reshape(*a.shape[:2], k, -1).transpose(0, 2, 1, 3)


def _join(a):
    return a.transpose(0, 2, 1, 3).reshape(a.shape[0], a.shape[2], -1)


def _flat(a):
    return a.reshape(-1, a.shape[-1])


def _attend(p, n, x, h, src, heads, mask):
    """h + attention(norm(h)); keys and values from src, or from norm(h) itself when src is None. n = stack and block, x = '' or 'x'."""
    w, cw = _norm(h, p[f"{n}m{x}"], p[f"{n}c{x}"])
    s = w if src is None else src
    q, k, v = (_split(a @ p[f"{n}{t}{x}"], heads) for a, t in ((w, "Q"), (s, "K"), (s, "V")))
    att = scaled_attention(q, k, v, True, mask)
    r = _join(att["out"])
    return h + r @ p[f"{n}A{x}"], (w, cw, s, q, k, v, att["alpha"], r)


def _attend_back(p, n, x, d, run, heads, G):
    """Slopes of one attention step: returns those of h and of src (None when it read itself)."""
    w, cw, s, q, k, v, a, r = run
    G[f"{n}A{x}"] = _flat(r).T @ _flat(d)
    dr = _split(d @ p[f"{n}A{x}"].T, heads)
    da = dr @ v.transpose(0, 1, 3, 2)
    de = a * (da - (a * da).sum(-1, keepdims=True)) / np.sqrt(q.shape[-1]).astype(a.dtype)
    dq, dk, dv = _join(de @ k), _join(de.transpose(0, 1, 3, 2) @ q), _join(a.transpose(0, 1, 3, 2) @ dr)
    for t, src, g in (("Q", w, dq), ("K", s, dk), ("V", s, dv)):
        G[f"{n}{t}{x}"] = _flat(src).T @ _flat(g)
    dw, ds = dq @ p[f"{n}Q{x}"].T, dk @ p[f"{n}K{x}"].T + dv @ p[f"{n}V{x}"].T
    if s is w:
        dw, ds = dw + ds, None
    dh, G[f"{n}m{x}"], G[f"{n}c{x}"] = _norm_back(dw, p[f"{n}m{x}"], cw)
    return d + dh, ds


def _stack(net, st, codes, causal, src=None, src_codes=None):
    p, k = net["p"], net["heads"]
    table = p["E" if st == "d" else "S"]
    h = table[codes] + sinusoid(codes.shape[1], table.shape[1]).astype(table.dtype)
    mask, runs = reading_mask(codes, codes.shape[1], causal), []
    mask = mask | (~mask.any(-1, keepdims=True) if codes.size else mask)          # an all-blank row reads anything; nothing is asked of it
    over = None if src is None else reading_mask(src_codes, codes.shape[1])
    for b in range(net["blocks"]):
        n = f"{st}{b}"
        h, r1 = _attend(p, n, "", h, None, k, mask)
        r2 = None
        if src is not None:
            h, r2 = _attend(p, n, "x", h, src, k, over)
        w, cw = _norm(h, p[f"{n}n"], p[f"{n}k"])
        g = np.maximum(w @ p[f"{n}F"] + p[f"{n}f"], 0)
        h = h + g @ p[f"{n}D"] + p[f"{n}g"]
        runs.append((r1, r2, w, cw, g))
    out, c = _norm(h, p[f"{st}M"], p[f"{st}C"])
    return out, (runs, c, codes)


def _stack_back(net, st, d, cache, G):
    p, k = net["p"], net["heads"]
    runs, c, codes = cache
    d, G[f"{st}M"], G[f"{st}C"] = _norm_back(d, p[f"{st}M"], c)
    dsrc = 0
    for b in range(net["blocks"] - 1, -1, -1):
        n, (r1, r2, w, cw, g) = f"{st}{b}", runs[b]
        G[f"{n}D"], G[f"{n}g"] = _flat(g).T @ _flat(d), d.sum((0, 1))
        dg = (d @ p[f"{n}D"].T) * (g > 0)
        G[f"{n}F"], G[f"{n}f"] = _flat(w).T @ _flat(dg), dg.sum((0, 1))
        dh, G[f"{n}n"], G[f"{n}k"] = _norm_back(dg @ p[f"{n}F"].T, p[f"{n}n"], cw)
        d = d + dh
        if r2 is not None:
            d, ds = _attend_back(p, n, "x", d, r2, k, G)
            dsrc = dsrc + ds
        d, _ = _attend_back(p, n, "", d, r1, k, G)
    name = "E" if st == "d" else "S"
    G[name] = np.zeros_like(p[name])
    np.add.at(G[name], codes, d)
    return dsrc


def transformer_forward(net, X, S=None) -> dict:
    """Run the network: a score for every possible answer, at every word.

    🗣️ Plain: each word gathers what it may from the words it is allowed to read (and from the source, if there is one), and then
    says how likely it finds each answer.
    💻 Developer: X (n, T), S (n, Ts) for 'encdec'. Returns {'z' (n, T, out), 'H' (n, T, H) last states, 'alpha' (one (n, heads, T, T)
    per block), 'cross' (one (n, heads, T, Ts) per block, or [])}. Rows at padding are not meaningful.
    🔬 Technical: with causal = True, z_t depends on x_1..x_t only (and on S).

    Hand-derived: changing the last word of a note leaves a decoder's scores at every earlier word exactly as they were; an
    encoder's move.
    """
    X = np.asarray(X)
    if (net["kind"] == "encdec") != (S is not None):
        raise ValueError("S goes with 'encdec', and only with it")
    src, enc = _stack(net, "e", np.asarray(S), False) if S is not None else (None, None)
    H, dec = _stack(net, "d", X, net["causal"], src, None if S is None else np.asarray(S))
    return {"z": H @ net["p"]["O"] + net["p"]["o"], "H": H, "alpha": [r[0][6] for r in dec[0]],
            "cross": [r[1][6] for r in dec[0]] if S is not None else [], "cache": (enc, dec)}


def _logp(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def transformer_word_loss(net, X, Y, S=None, batch: int = 500):
    """How surprised the network was at each answer it was asked for.

    🗣️ Plain: a mark for every word: 0 if the network was sure of the right one, larger the less it expected it.
    💻 Developer: returns (n, T) float64, −ln p(Y) where Y > 0 and nan elsewhere.
    🔬 Technical: teacher-forced negative log-likelihood in nats; its mean over the asked places is the cross-entropy.

    Hand-derived: with O = 0 and o = 0 every asked place has loss ln(out).
    """
    out = []
    for i in range(0, len(X), batch):
        y = np.asarray(Y[i:i + batch])
        lp = _logp(transformer_forward(net, X[i:i + batch], None if S is None else S[i:i + batch])["z"].astype(float))
        out.append(np.where(y > 0, -np.take_along_axis(lp, np.maximum(y - 1, 0)[..., None], -1)[..., 0], np.nan))
    return np.concatenate(out)


def transformer_loss_grad(net, X, Y, S=None, train=None) -> dict:
    """The mean surprise over the answers asked for, and its slope for every weight being trained.

    🗣️ Plain: how wrong the network was on this handful, and which way to nudge each number.
    💻 Developer: returns {'loss', 'grads'}; train = names of the weights to learn (None = all). If only O and o are trained, the
    stacks are frozen and the pass back through them is skipped. About three forward passes otherwise.
    🔬 Technical: reverse mode through the pre-norm blocks; in 'encdec' the decoder's reads of the source send their slopes to it.

    Hand-derived: with O = 0 and o = 0 the loss is ln(out) and the slope in o_c is 1/out − the share of answers that are c.
    """
    out, Y, p, G = transformer_forward(net, X, S), np.asarray(Y), net["p"], {}
    at = np.nonzero(Y)
    lp, y = _logp(out["z"][at]), Y[at] - 1
    m = len(y)
    loss = float(-lp[np.arange(m), y].mean())
    d = np.exp(lp)
    d[np.arange(m), y] -= 1
    d /= m
    G["O"], G["o"] = out["H"][at].T @ d, d.sum(0)
    if train is None or set(train) - {"O", "o"}:
        dh = np.zeros_like(out["H"])
        dh[at] = d @ p["O"].T
        enc, dec = out["cache"]
        ds = _stack_back(net, "d", dh, dec, G)
        if enc is not None:
            _stack_back(net, "e", ds, enc, G)
    return {"loss": loss, "grads": G if train is None else {k: G[k] for k in train}}


def transformer_fit(net, X, Y, X_val=None, Y_val=None, S=None, S_val=None, steps: int = 1000, batch: int = 64, lr: float = 0.003,
                    clip: float = 1.0, train=None, checks: int = 10, seed: int = SEED) -> dict:
    """Train by handfuls with Adam; with held-back notes, keep the version that did best on them.

    🗣️ Plain: show it a handful of notes, nudge its numbers to shrink its surprise, and repeat. Weights not on the list stay as they were:
    that is what "frozen" means.
    💻 Developer: batches run through a fresh permutation of the notes each pass; slopes × min(1, clip/‖g‖); the Adam step falls along a
    half cosine from lr to 0 after a 5% linear warm-up. Checked `checks` times on (X_val, Y_val). Returns {'net', 'loss' (steps,), 'val'
    (checks + 1,), 'at' (the steps checked), 'best'}; the net passed in is unchanged. Without held-back notes the last version is kept.
    🔬 Technical: minimises the mean cross-entropy over the asked places. Not convex; no convergence guarantee. The kept version's
    held-back loss is optimistic, because it was chosen on it.

    Hand-derived: steps = 0 returns the start; with train = ('O', 'o') every other weight is returned bit for bit. A decoder learns
    the rule "the next word is this one plus 1" to a loss below 0.05.
    """
    net = dict(net, p={k: v.copy() for k, v in net["p"].items()})
    names, state, rng = list(net["p"]) if train is None else list(train), {}, np.random.default_rng(seed)
    params, order, warm = [net["p"][k] for k in names], np.empty(0, int), max(1, int(0.05 * steps))
    marks = sorted({round(i * steps / checks) for i in range(1, checks + 1)} - {0})
    copy = lambda: {k: net["p"][k].copy() for k in names}
    held = lambda: float(np.nanmean(transformer_word_loss(net, X_val, Y_val, S_val)))
    val, loss, best, kept = ([held()], [], 0, copy()) if X_val is not None else ([], [], 0, None)
    for i in range(steps):
        if len(order) < min(batch, len(X)):
            order = np.concatenate([order, rng.permutation(len(X))])
        idx, order = order[:batch], order[batch:]
        long = int((X[idx] > 0).sum(1).max())                                            # drop columns that are blank in every note drawn
        g = transformer_loss_grad(net, X[idx, :long], Y[idx, :long], None if S is None else S[idx], train)
        size = np.sqrt(sum(float((a * a).sum()) for a in g["grads"].values()))
        rate = lr * min(1.0, (i + 1) / warm) * 0.5 * (1 + np.cos(np.pi * i / steps))
        adam_step(params, [g["grads"][k] * min(1.0, clip / (size + 1e-12)) for k in names], state, rate)
        loss.append(g["loss"])
        if X_val is not None and i + 1 in marks:
            val.append(held())
            if val[-1] < min(val[:-1]):
                best, kept = i + 1, copy()
    if kept is not None:
        net["p"].update(kept)
    return {"net": net, "loss": np.array(loss), "val": np.array(val), "at": [0, *marks], "best": best if X_val is not None else steps}


def transformer_write(net, start: int, stop: int, S=None, n: int | None = None, longest: int = 40, seed: int | None = None, prefix=None):
    """Let a network write: name the next word, add it to the note, ask again.

    🗣️ Plain: predictive text left running. It only ever sees what it has written so far, plus the source if it has one.
    💻 Developer: one note per row of S (or n notes, or one per row of prefix, equal-length rows of codes that follow start). seed None =
    always the likeliest word (greedy); a number = draw words by their chances. Returns (codes (n, ≤ longest), 0 after stop; chance
    (n, ≤ longest) given to each word written). Re-reads the note for every word: O(longest) forward passes.
    🔬 Technical: greedy decoding is not a search for the most probable whole note. The network conditions on its own words, which it
    never did in training (teacher forcing).

    Hand-derived: a decoder trained on "this one plus 1" and started at 1 writes 2, 3, 4, 5.
    """
    if prefix is not None:
        n, prefix = len(prefix), np.asarray(prefix)
    elif S is not None:
        n, prefix = len(S), np.zeros((len(S), 0), int)
    else:
        prefix = np.zeros((n, 0), int)
    rng = None if seed is None else np.random.default_rng(seed)
    X, chance, going = np.concatenate([np.full((n, 1), start), prefix], 1), np.zeros((n, 0)), np.ones(n, bool)
    first = X.shape[1]
    while going.any() and X.shape[1] - first < longest:
        P = np.exp(_logp(transformer_forward(net, np.where(X > 0, X, stop), S)["z"][:, -1].astype(float)))
        w = P.argmax(1) if rng is None else np.minimum((P.cumsum(1) < rng.random((n, 1))).sum(1), P.shape[1] - 1)
        X = np.c_[X, np.where(going, w + 1, 0)]
        chance = np.c_[chance, np.where(going, P[np.arange(n), w], np.nan)]
        going = going & (w + 1 != stop)
    return X[:, first:], chance
