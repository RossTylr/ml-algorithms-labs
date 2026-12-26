"""shared.methods.efficient — attention over long records without holding the whole table (module 18, Transformers, 18.03.03): the
block-by-block exact form behind FlashAttention (Dao et al. 2022), three shortcuts that compute something else (a sliding window; the
ProbSparse queries of Zhou et al. 2021; the linear form of Katharopoulos et al. 2020), and soft prompts for a frozen decoder (Lester,
Al-Rfou and Constant 2021).

Conventions. One record, one head: Q, K (n, d), V (n, d_v); row i of all three is step i. causal = True: step i reads steps 0..i only.
Every function returns the blends (n, d_v) and never the shares, since holding the n × n table is what they avoid. They run forwards
only: nothing here stores or recomputes shares for a backward pass.

FlashAttention itself is a GPU kernel whose tiles are sized to fit fast on-chip memory. flash_attention has its arithmetic and its memory
growth, in NumPy; it says nothing about GPU speed."""
from __future__ import annotations

import numpy as np

from .autoencoders import adam_step
from .transformers import transformer_loss_grad, transformer_word_loss

__all__ = ["flash_attention", "window_attention", "probsparse_attention", "linear_attention", "prompt_join", "prompt_fit"]

SEED = 42


def flash_attention(Q, K, V, block: int = 256, causal: bool = False):
    """Exact softmax attention, one small tile of the table at a time, each thrown away after use.

    🗣️ Plain: count a long corridor of beds a bay at a time, keeping a running total, instead of drawing the whole ward plan first.
    💻 Developer: Q (t, d), K (n, d), V (n, d_v). For each block of queries keep m (largest score so far), s (sum of e^(score − m)), o (sum
    of e^(score − m)·v); when a tile raises m, multiply s and o by e^(old m − new m) first. Returns o / s, (t, d_v). O(t·n·d) time;
    O(t·d_v + block²) memory beyond the inputs.
    🔬 Technical: softmax(QKᵀ/√d)V exactly, up to rounding: log-sum-exp is associative, so the shares' numerators and denominator can be
    accumulated over any partition of the keys.

    Hand-derived: d = 1, q = 1, keys ln 2, 0, ln 4, 0, values 1, 2, 3, 4, block 2: after the first tile m = ln 2, s = 1.5, o = 2; the
    second raises m to ln 4, so s = 0.75 + 1.25 = 2, o = 1 + 4 = 5: blend 2.5.
    """
    Q, K, V = np.asarray(Q), np.asarray(K), np.asarray(V)
    root, out = np.sqrt(Q.shape[1]).astype(Q.dtype), np.empty((len(Q), V.shape[1]), V.dtype)
    for i in range(0, len(Q), block):
        q = Q[i:i + block]
        m, s, o = np.full((len(q), 1), -np.inf, Q.dtype), np.zeros((len(q), 1), Q.dtype), np.zeros((len(q), V.shape[1]), V.dtype)
        for j in range(0, min(len(K), i + len(q)) if causal else len(K), block):
            e = q @ K[j:j + block].T
            e /= root
            if causal and j + block > i:
                e[np.arange(j, j + e.shape[1]) > np.arange(i, i + len(q))[:, None]] = -np.inf
            top = np.maximum(m, e.max(1, keepdims=True))
            old = np.exp(m - top)
            e -= top
            np.exp(e, out=e)
            s, o, m = s * old + e.sum(1, keepdims=True), o * old + e @ V[j:j + block], top
        out[i:i + block] = o / s
    return out


def window_attention(Q, K, V, window: int, block: int = 256):
    """Each step reads itself and the steps just before it, and nothing older.

    🗣️ Plain: a nurse who reads only the last few pages of the notes, however thick the folder.
    💻 Developer: step i reads steps max(0, i − window + 1)..i. Returns (n, d_v). O(n·(window + block)·d) time; O(n·d_v + block·(window
    + block)) memory beyond the inputs.
    🔬 Technical: softmax over a causal band of the table; equal to causal softmax attention when window ≥ n. Stacked layers would widen
    the reach; one layer cannot.

    Hand-derived: equal scores, values 1, 2, 3, 6, window 2: 1, 1.5, 2.5, 4.5.
    """
    Q, K, V = np.asarray(Q), np.asarray(K), np.asarray(V)
    root, out = np.sqrt(Q.shape[1]).astype(Q.dtype), np.empty_like(V)
    for i in range(0, len(Q), block):
        q, a = Q[i:i + block], max(0, i - window + 1)
        e = q @ K[a:i + len(q)].T
        e /= root
        age = np.arange(i, i + len(q))[:, None] - np.arange(a, i + len(q))
        e[(age < 0) | (age >= window)] = -np.inf
        e -= e.max(1, keepdims=True)
        np.exp(e, out=e)
        out[i:i + block] = e @ V[a:i + len(q)] / e.sum(1, keepdims=True)
    return out


def probsparse_attention(Q, K, V, factor: float = 5.0, causal: bool = False, seed: int = SEED, block: int = 256):
    """Informer's shortcut: only the few queries that look choosy do the reading; the others take a plain average.

    🗣️ Plain: ask every step a few test questions, let the pickiest handful read the whole record, and hand everyone else the average.
    💻 Developer: u = min(n, ⌈factor·ln n⌉). Each query scores u keys drawn at random; its mark is the largest of them minus their sum / n;
    the u best-marked queries read exactly (flash_attention's tiles), the rest get the mean of V (causal: of V up to their own step; the
    sampled keys ignore the order). Returns (blends (n, d_v), chosen (u,) sorted). O(n·ln n·d) time and O(n·d_v) memory beyond the inputs.
    🔬 Technical: the max-mean measurement M̄ of Zhou et al. (2021), eq. 4, on a random sample with the other pairs filled with zero in
    the mean. An unchosen query's output is exact when Σ_j (share_j − 1/n)·v_j = 0: uniform shares are enough, not necessary.

    Hand-derived: keys 0, 0, 0, 0, values 1, 2, 3, 6: every share is ¼, so every blend is 3 whoever is chosen; causal means are 1, 1.5, 2, 3.
    """
    Q, K, V, rng = np.asarray(Q), np.asarray(K), np.asarray(V), np.random.default_rng(seed)
    n, root = len(Q), np.sqrt(Q.shape[1]).astype(Q.dtype)
    u, mark = min(n, int(np.ceil(factor * np.log(max(n, 2))))), np.empty(n)
    for i in range(0, n, block):
        q = Q[i:i + block]
        e = np.einsum("id,ijd->ij", q, K[rng.integers(0, n, (len(q), u))]) / root
        mark[i:i + block] = e.max(1) - e.sum(1) / n
    chosen = np.sort(np.argsort(-mark, kind="stable")[:u])
    out = np.cumsum(V, 0) / np.arange(1, n + 1, dtype=V.dtype)[:, None] if causal else np.repeat(V.mean(0, keepdims=True), n, 0)
    for i in chosen:
        end = i + 1 if causal else n
        out[i] = flash_attention(Q[i:i + 1], K[:end], V[:end], max(block, 1))[0]
    return out, chosen


def linear_attention(Q, K, V, causal: bool = False, block: int = 256):
    """Swap the softmax for a score that lets one running summary stand in for the whole record.

    🗣️ Plain: keep one summary card for the record and update it at each step, instead of going back to the pages.
    💻 Developer: φ(x) = elu(x) + 1; card A = Σ φ(k) vᵀ (d, d_v) and z = Σ φ(k); blend φ(q) A / (φ(q)·z). Causal: running sums, a block at a
    time. O(n·d·d_v) time; O(n·d_v + n·d + block·d·d_v) memory beyond the inputs.
    🔬 Technical: attention with the kernel φ(q)·φ(k) in place of exp(q·k/√d) (Katharopoulos et al. 2020): another function, not an
    approximation of the softmax.

    Hand-derived: d = 1, q = 0 (φ = 1), keys 0 and 2 (φ = 1, 3), values 4 and 8: (4 + 24) / 4 = 7.
    """
    phi = lambda x: np.where(x > 0, x + 1, np.exp(np.minimum(x, 0)))
    q, k, V = phi(np.asarray(Q)), phi(np.asarray(K)), np.asarray(V)
    if not causal:
        return (q @ (k.T @ V)) / (q @ k.sum(0))[:, None]
    out, A, z = np.empty_like(V), np.zeros((k.shape[1], V.shape[1]), V.dtype), np.zeros(k.shape[1], V.dtype)
    for i in range(0, len(q), block):
        a = A + np.cumsum(k[i:i + block, :, None] * V[i:i + block, None, :], 0)
        c = z + np.cumsum(k[i:i + block], 0)
        out[i:i + block] = np.einsum("id,idv->iv", q[i:i + block], a) / np.einsum("id,id->i", q[i:i + block], c)[:, None]
        A, z = a[-1].copy(), c[-1].copy()
    return out


def prompt_join(net, prompt, X, Y=None):
    """Put a learned prompt in front of every record, leaving the network as it is.

    🗣️ Plain: clip the same short card of instructions to the front of every record; the reader does not change.
    💻 Developer: prompt (P, H) becomes P new rows of E, codes V + 1..V + P; X gains P columns in front, and Y P zeros (nothing asked there).
    Returns (net, X) or (net, X, Y); the other weights are shared with the net passed in, not copied.
    🔬 Technical: input [P_e; X_e] ∈ ℝ^((P+n)×H), eq. in section 2 of Lester et al. (2021). Every word moves P places on.

    Hand-derived: a net with 3 codes, prompt of 2 rows, X = (1, 3): X becomes (4, 5, 1, 3), Y = (0, 2) becomes (0, 0, 0, 2).
    """
    E, X = net["p"]["E"], np.asarray(X)
    P = len(prompt)
    new = dict(net, p={**net["p"], "E": np.concatenate([E, np.asarray(prompt, E.dtype)])})
    front = np.broadcast_to(np.arange(len(E), len(E) + P), (len(X), P))
    joined = np.concatenate([front, X], 1)
    return (new, joined) if Y is None else (new, joined, np.concatenate([np.zeros((len(X), P), int), np.asarray(Y)], 1))


def prompt_fit(net, X, Y, X_val, Y_val, length: int = 8, steps: int = 500, batch: int = 64, lr: float = 0.03, clip: float = 1.0,
               checks: int = 10, seed: int = SEED) -> dict:
    """Prompt tuning: the network stays frozen and only a few made-up words in front of the record are learned.

    🗣️ Plain: the reader's training is over; keep rewriting the instruction card until the reader gives the answers wanted.
    💻 Developer: the prompt starts as `length` rows of E drawn at random (blank row left out); Adam on those length·H numbers, half-cosine
    step with a 5% warm-up, slopes × min(1, clip/‖g‖). Checked `checks` times on the held-back records. Returns {'prompt' (length, H),
    lowest held-back loss, 'val' (checks + 1,)}. Each step costs a full pass forwards and back.
    🔬 Technical: min over P_e of the mean cross-entropy with θ fixed (Lester et al. 2021). Not convex; the kept prompt's held-back loss is
    optimistic, because it was chosen on it.

    Hand-derived: steps = 0 returns the starting rows, each a row of E; the net passed in is never changed. A prompt can make a decoder
    trained on "copy the first word" answer with one word whatever the record says.
    """
    rng, E = np.random.default_rng(seed), net["p"]["E"]
    prompt = E[rng.integers(1, len(E), length)].copy()
    big, Xp, Yp = prompt_join(net, prompt, X, Y)
    _, Xv, Yv = prompt_join(net, prompt, X_val, Y_val)
    rows, state = big["p"]["E"][len(E):], {}                                         # a view: Adam's in-place steps reach the network
    held = lambda: float(np.nanmean(transformer_word_loss(big, Xv, Yv)))
    val, kept, warm = [held()], prompt.copy(), max(1, int(0.05 * steps))
    marks = {round(i * steps / checks) for i in range(1, checks + 1)} - {0}
    for i in range(steps):
        idx = rng.choice(len(X), min(batch, len(X)), replace=False)
        g = transformer_loss_grad(big, Xp[idx], Yp[idx], train=("E",))["grads"]["E"][len(E):]
        rate = lr * min(1.0, (i + 1) / warm) * 0.5 * (1 + np.cos(np.pi * i / steps))
        adam_step([rows], [g * min(1.0, clip / (np.sqrt(float((g * g).sum())) + 1e-12))], state, rate)
        if i + 1 in marks:
            val.append(held())
            if val[-1] < min(val[:-1]):
                kept = rows.copy()
    return {"prompt": kept, "val": np.array(val)}
