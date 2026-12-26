"""shared.methods.experts — mixture of experts from scratch in NumPy (module 18, Transformers, 18.03.02): a gate that sends each word, or
each whole note, to k of M small layers, inside one transformer block that ends in one yes/no chance per note.

Conventions. X is notes × words of integer codes, 0 = padding, always at the end; y is 0 or 1. A network is a dict: 'experts' M, 'k',
'unit' ('word' | 'note': what the gate sends as one parcel), 'heads' and 'p', the weights: E word table; d0Q K V A m c the attention step
and its norm; n, t the norm before the experts; G, r the gate; F (M, H, W), f (M, W), D (M, W, H), g (M, H) the experts; M, C the last
norm; O, o the output. The block is pre-norm: h ← h + attention(norm h), h ← h + experts(norm h); the read-out averages norm(h) over the
note's words. The same code covers M = 1 (an ordinary block), k < M (sparse) and k = M (every expert blended).

Cost: a parcel passes through k experts, not M: O(n·T·k·H·W) for the experts, O(parcels·M·H) for the gate, whatever is stored."""
from __future__ import annotations

import numpy as np

from .autoencoders import adam_step
from .convseq import _norm, _norm_back
from .selfattention import sinusoid
from .transformers import _attend, _attend_back, reading_mask

__all__ = ["gate_shares", "balance_loss", "moe_layer", "moe_init", "moe_forward", "moe_chance", "moe_loss_grad", "moe_fit"]

SEED = 42


def gate_shares(Z, k: int = 1) -> dict:
    """The gate's decision: a share for every expert, and the k with the largest shares.

    🗣️ Plain: the triage desk scores every specialist for this patient, turns the scores into shares adding to 1, and calls the top k.
    💻 Developer: Z (n, M) scores; returns {'share' (n, M), 'chosen' (n, M) bool with k True per row}. Ties go to the lower number.
    🔬 Technical: p = softmax(z), S = top-k(p). S is piecewise constant in z, so its slope is 0 wherever it exists; the gate learns only
    through the factor p_i on the chosen experts' output (Fedus et al. 2022).

    Hand-derived: z = (ln 6, ln 3, 0): shares 0.6, 0.3, 0.1; k = 1 calls the first, k = 2 the first two.
    """
    Z = np.asarray(Z)
    p = np.exp(Z - Z.max(-1, keepdims=True))
    p = p / p.sum(-1, keepdims=True)
    S = np.zeros(p.shape, bool)
    np.put_along_axis(S, np.argsort(-p, -1, kind="stable")[:, :k], True, -1)
    return {"share": p, "chosen": S}


def balance_loss(share, chosen):
    """A penalty for sending everyone to the same expert.

    🗣️ Plain: multiply how busy each specialist is by how much the desk favours them, and add up. Favouring the busy ones costs more.
    💻 Developer: share, chosen (n, M) from gate_shares; returns (loss, slope of the loss in share (n, M)).
    🔬 Technical: L_b = M Σ_i f_i P_i, f_i = the fraction of dispatches to i (held constant), P_i = the mean share (Fedus et al. 2022, eq. 4).
    An even split of both gives 1. The value is not bounded below by 1: it is under 1 if the favoured are not the busy.

    Hand-derived: two parcels, shares (0.8, 0.2) and (0.6, 0.4), k = 1: f = (1, 0), P = (0.7, 0.3), L_b = 2·0.7 = 1.4; slope (1, 0) for
    each parcel. Shares (0.8, 0.2) and (0.2, 0.8): f = P = (½, ½), L_b = 1.
    """
    n, M = share.shape
    f = chosen.sum(0) / chosen.sum()
    return float(M * (f * share.mean(0)).sum()), np.broadcast_to((M * f / n).astype(share.dtype), share.shape)


def _expert(p, i, w):
    g = np.maximum(w @ p["F"][i] + p["f"][i], 0)
    return g, g @ p["D"][i] + p["g"][i]


def moe_layer(p: dict, W, k: int = 1, parcel=None, given=None) -> dict:
    """Send each parcel to its experts and add up what they say, weighted by the gate's shares.

    🗣️ Plain: each patient sees only the specialists called. Their advice counts in proportion to how sure the desk was.
    💻 Developer: W (n, H) rows; parcel (n,) = which parcel a row belongs to (default: each row its own); a parcel's gate reads the mean of
    its rows. given (parcels,) = expert numbers fixed in advance, weight 1, gate unused. Loops over experts on the rows sent to each:
    O(n·k·H·W). Returns {'out' (n, H), 'share', 'chosen' (parcels, M), 'cache'}.
    🔬 Technical: y(x) = Σ_{i∈S(x)} p_i(x)·E_i(x), E_i(x) = D_iᵀ relu(F_iᵀx + f_i) + g_i. With k = 1 this is the Switch layer; with
    k = M, the soft mixture. The shares are not rescaled to sum to 1 over S.

    Hand-derived: one input x = 2, experts x, 10x, −x (as relu units on x > 0), scores (ln 6, ln 3, 0): k = 1 gives 0.6·2 = 1.2; k = 2 gives
    1.2 + 0.3·20 = 7.2; k = 3 gives 7.2 − 0.2 = 7.0; given = 2 gives 20 (numbering from 1).
    """
    n, M = len(W), len(p["F"])
    u = np.arange(n) if parcel is None else np.asarray(parcel)
    m = int(u[-1]) + 1 if n else 0
    size = np.bincount(u, minlength=m).astype(W.dtype)
    if given is None:
        if parcel is None:
            A = W
        else:
            A = np.zeros((m, W.shape[1]), W.dtype)
            np.add.at(A, u, W)
            A /= size[:, None]
        g = gate_shares(A @ p["G"] + p["r"], k)
        weight = g["share"]
    else:
        A, chosen = None, np.zeros((m, M), bool)
        chosen[np.arange(m), given] = True
        g = {"share": chosen.astype(W.dtype), "chosen": chosen}
        weight = g["share"]
    out, runs = np.zeros_like(W), []
    for i in range(M):
        at = np.flatnonzero(g["chosen"][u, i])
        h, e = _expert(p, i, W[at])
        out[at] += weight[u[at], i][:, None] * e
        runs.append((at, h, e))
    return {"out": out, **g, "cache": (W, u, size, A, weight, runs)}


def _layer_back(p, run, d, G, balance: float):
    """Slopes of moe_layer: fills G for F f D g (and G r), returns the slope of W."""
    W, u, size, A, weight, runs = run["cache"]
    dW, dp = np.zeros_like(W), np.zeros_like(weight)
    for t in ("F", "f", "D", "g"):
        G[t] = np.zeros_like(p[t])
    for i, (at, h, e) in enumerate(runs):
        if not len(at):
            continue
        np.add.at(dp[:, i], u[at], (d[at] * e).sum(1))
        q = weight[u[at], i][:, None] * d[at]
        G["D"][i], G["g"][i] = h.T @ q, q.sum(0)
        dh = (q @ p["D"][i].T) * (h > 0)
        G["F"][i], G["f"][i] = W[at].T @ dh, dh.sum(0)
        dW[at] += dh @ p["F"][i].T
    if A is None:
        G["G"], G["r"] = np.zeros_like(p["G"]), np.zeros_like(p["r"])
        return dW, 0.0
    lb, sb = balance_loss(weight, run["chosen"])
    dp = dp + balance * sb
    dz = weight * (dp - (weight * dp).sum(1, keepdims=True))
    G["G"], G["r"] = A.T @ dz, dz.sum(0)
    back = dz @ p["G"].T
    return dW + back[u] / size[u][:, None], lb


def moe_init(vocab: int, experts: int = 6, k: int = 1, unit: str = "word", hidden: int = 32, width: int = 32, heads: int = 2,
             seed: int = SEED, dtype=np.float32) -> dict:
    """A fresh one-block transformer whose small layer is a set of experts, before any learning.

    🗣️ Plain: random starting numbers for every word, every specialist and the desk that chooses between them.
    💻 Developer: returns the dict described at the top. Weights: experts·(2·H·W + W + H) for the experts, (H + 1)·M for the gate.
    🔬 Technical: Glorot-uniform matrices, zero offsets, unit gains, N(0, 1) word table. The gate starts at small random scores, so the
    opening choice of expert is an accident of the seed.

    Hand-derived: vocab 5, hidden 2, width 3, one head: E 12, attention 16 + 4, norms 4 + 4, output 3; two experts 2·(12 + 3 + 2) = 34; gate
    6: 83 weights.
    """
    if hidden % heads or hidden % 2:
        raise ValueError("hidden must be even and a multiple of heads")
    if not 1 <= k <= experts or unit not in ("word", "note"):
        raise ValueError("need 1 <= k <= experts and unit 'word' or 'note'")
    rng, H = np.random.default_rng(seed), hidden
    u = lambda a, b, *s: (rng.uniform(-1, 1, (*s, a, b)) * np.sqrt(6 / (a + b))).astype(dtype)
    one, zero = (lambda *s: np.ones(s, dtype)), (lambda *s: np.zeros(s, dtype))
    p = {"E": rng.normal(size=(vocab + 1, H)).astype(dtype)} | {f"d0{t}": u(H, H) for t in "QKVA"} | {"d0m": one(H), "d0c": zero(H)}
    p |= {"n": one(H), "t": zero(H), "F": u(H, width, experts), "f": zero(experts, width), "D": u(width, H, experts), "g": zero(experts, H)}
    p |= {"G": u(H, experts), "r": zero(experts), "M": one(H), "C": zero(H), "O": u(H, 1), "o": zero(1)}
    return {"experts": experts, "k": k, "unit": unit, "heads": heads, "p": p}


def moe_forward(net: dict, X, given=None) -> dict:
    """Read notes: one score each, and which experts every word or note was sent to.

    🗣️ Plain: the words read each other, the desk sends each word (or the whole note) to its specialists, and the average is scored.
    💻 Developer: X (n, T). Returns {'z' (n,) log-odds, 'share', 'chosen' (n, T, M) for unit 'word' with nan / False at blanks, (n, M) for
    'note'}. given (n,) sends whole notes to fixed experts.
    🔬 Technical: z = mean_t norm(h_t)·O + o. With 'word' the routes of one note's words may differ and depend on the whole note, because
    the gate reads after the attention step.

    Hand-derived: blanks at the end change nothing; with D = 0 and g = 0 the experts add nothing, whatever the gate says.
    """
    X, p = np.asarray(X), net["p"]
    real = X > 0
    h = p["E"][X] + sinusoid(X.shape[1], p["E"].shape[1]).astype(p["E"].dtype)
    mask = reading_mask(X, X.shape[1])
    h, ra = _attend(p, "d0", "", h, None, net["heads"], mask)
    w, cw = _norm(h, p["n"], p["t"])
    where = np.nonzero(real)
    run = moe_layer(p, w[where], net["k"], where[0] if net["unit"] == "note" or given is not None else None, given)
    h = h.copy()
    h[where] += run["out"]
    H, c = _norm(h, p["M"], p["C"])
    count = real.sum(1).astype(H.dtype)
    pool = (H * real[..., None]).sum(1) / count[:, None]
    share, chosen = run["share"], run["chosen"]
    if share.shape[0] != len(X) or (net["unit"] == "word" and given is None):
        share, chosen = np.full((*X.shape, net["experts"]), np.nan, h.dtype), np.zeros((*X.shape, net["experts"]), bool)
        share[where], chosen[where] = run["share"], run["chosen"]
    return {"z": (pool @ p["O"] + p["o"])[:, 0], "share": share, "chosen": chosen, "cache": (X, real, ra, cw, where, run, c, count, pool)}


def moe_chance(net: dict, X, given=None, batch: int = 500) -> np.ndarray:
    """The network's chance of "yes" for each note.

    🗣️ Plain: the score turned into a chance between 0 and 1.
    💻 Developer: (n,) float64, 1/(1 + e^−z), in batches.
    🔬 Technical: the inverse logit of moe_forward's z; nothing makes it calibrated.

    Hand-derived: with O = 0 and o = ln 3 every note gets 0.75.
    """
    z = [moe_forward(net, X[i:i + batch], None if given is None else given[i:i + batch])["z"] for i in range(0, len(X), batch)]
    return 1 / (1 + np.exp(-np.concatenate(z).astype(float)))


def moe_loss_grad(net: dict, X, y, balance: float = 0.0, given=None) -> dict:
    """The mean surprise at the true answers, plus the penalty for crowding, and the slope for every weight.

    🗣️ Plain: how wrong the network was on this handful, how lopsided the desk was, and which way to nudge each number.
    💻 Developer: returns {'loss' (without the penalty), 'balance' (L_b), 'load' (M,) the fraction sent to each expert, 'grads'}. An expert no one was sent to gets slope 0.
    🔬 Technical: L = mean BCE + λ·L_b; reverse mode with the choice of experts held fixed (it is locally constant).

    Hand-derived: with O = 0, o = 0 the loss is ln 2 and the slope in o is ½ − the share of notes marked 1.
    """
    out, p, G = moe_forward(net, X, given), net["p"], {}
    X, real, ra, cw, where, run, c, count, pool = out["cache"]
    y, z = np.asarray(y).astype(pool.dtype), out["z"]
    loss = float((np.logaddexp(0, z) - y * z).mean())
    d = ((1 / (1 + np.exp(-z)) - y) / len(y))[:, None]
    G["O"], G["o"] = pool.T @ d, d.sum(0)
    dH = ((d @ p["O"].T) / count[:, None])[:, None, :] * real[..., None]
    dh, G["M"], G["C"] = _norm_back(dH, p["M"], c)
    dW, lb = _layer_back(p, run, dh[where], G, balance)
    dw = np.zeros_like(dh)
    dw[where] = dW
    a, G["n"], G["t"] = _norm_back(dw, p["n"], cw)
    dh, _ = _attend_back(p, "d0", "", dh + a, ra, net["heads"], G)
    G["E"] = np.zeros_like(p["E"])
    np.add.at(G["E"], X, dh)
    return {"loss": loss, "balance": lb, "load": run["chosen"].sum(0) / run["chosen"].sum(), "grads": G}


def moe_fit(net: dict, X, y, X_val, y_val, balance: float = 0.0, given=None, given_val=None, steps: int = 1000, batch: int = 64,
            lr: float = 0.003, clip: float = 1.0, checks: int = 20, seed: int = SEED) -> dict:
    """Train by handfuls with Adam and keep the version that did best on held-back notes.

    🗣️ Plain: show it a handful of notes, nudge its numbers, repeat; keep the best version seen.
    💻 Developer: as transformers.transformer_fit (slopes clipped to length `clip`, 5% warm-up, half-cosine fall to 0), with the penalty
    λ = balance in the slopes but not in the held-back score. Returns {'net', 'loss' (steps,), 'load' (steps, M) the fraction of each
    batch's dispatches per expert, 'val' (checks + 1,), 'best'}; the net passed in is unchanged.
    🔬 Technical: not convex, and the objective jumps where a parcel's top-k set changes; no convergence guarantee. The kept version's
    held-back loss is optimistic, because it was chosen on it.

    Hand-derived: steps = 0 returns the start; a rule "yes if the note holds word 1" is learnt to a loss below 0.05.
    """
    net = dict(net, p={k: v.copy() for k, v in net["p"].items()})
    names, state, rng = list(net["p"]), {}, np.random.default_rng(seed)
    params, order, warm = [net["p"][k] for k in names], np.empty(0, int), max(1, int(0.05 * steps))
    marks = {round(i * steps / checks) for i in range(1, checks + 1)} - {0}
    copy = lambda: {k: v.copy() for k, v in net["p"].items()}

    def held():
        q = np.clip(moe_chance(net, X_val, given_val), 1e-12, 1 - 1e-12)
        return float(-np.where(np.asarray(y_val) == 1, np.log(q), np.log(1 - q)).mean())

    val, loss, load, best, kept = [held()], [], [], 0, copy()
    for i in range(steps):
        if len(order) < min(batch, len(X)):
            order = np.concatenate([order, rng.permutation(len(X))])
        idx, order = order[:batch], order[batch:]
        x = X[idx, :int((X[idx] > 0).sum(1).max())]
        gv = None if given is None else given[idx]
        g = moe_loss_grad(net, x, y[idx], balance, gv)
        size = np.sqrt(sum(float((a * a).sum()) for a in g["grads"].values()))
        rate = lr * min(1.0, (i + 1) / warm) * 0.5 * (1 + np.cos(np.pi * i / steps))
        adam_step(params, [(g["grads"][k] * min(1.0, clip / (size + 1e-12))).astype(net["p"][k].dtype) for k in names], state, rate)
        loss.append(g["loss"])
        load.append(g["load"])
        if i + 1 in marks:
            val.append(held())
            if val[-1] < min(val[:-1]):
                best, kept = i + 1, copy()
    net["p"].update(kept)
    return {"net": net, "loss": np.array(loss), "load": np.array(load), "val": np.array(val), "best": best}
