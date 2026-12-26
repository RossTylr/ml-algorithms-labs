"""shared.methods.lora — low-rank adapters and few-bit weights for a small transformer, from scratch in NumPy (module 28, LLM
Techniques, 28.05.01): LoRA (Hu et al. 2021), block-wise rounding to an even or a normal-quantile grid, and the two together, which
is QLoRA (Dettmers et al. 2023).

Conventions. A network is the dict of shared.methods.transformers; a weight table W (a, b) multiplies a row state from the right,
h W. An adapter for the table called n is a pair: n.down (a, r) and n.up (r, b); the table in use is W + down · up. `extra` names the
tables that are trained outright beside the adapters (the new output layer O, o). Rounded tables are held as codes, one scale per
block of `block` consecutive weights (row by row), and turned back into 32-bit numbers to be used: this module saves storage, not time.
Departures from the papers: no α/r factor (it is folded into the step size), no adapter dropout, block scales kept at 32 bits."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm as _normal

from .autoencoders import adam_step
from .transformers import transformer_loss_grad, transformer_word_loss

__all__ = ["lora_init", "lora_merge", "lora_fit", "grid_levels", "quantise", "dequantise", "quantise_net"]

SEED = 42


def lora_init(net, names, rank: int, seed: int = SEED) -> dict:
    """Fresh adapters for the named tables: they change nothing until they are trained.

    🗣️ Plain: a blank correction slip pinned to each page of a printed manual. The page is never rewritten.
    💻 Developer: {n.down (a, r) ~ N(0, 1/r), n.up (r, b) = 0} for each name; rank 0 gives {}. O(r·(a + b)) numbers per table.
    🔬 Technical: ΔW = down·up has rank ≤ r and is 0 at the start, so training starts at the frozen network. ∂L/∂down = G upᵀ = 0
    at the first step, so down cannot move yet; up moves only if G ≠ 0 (with an output layer that starts at 0, G = 0 and up waits a step).

    Hand-derived: a 64 × 64 table at rank 2 has 2·(64 + 64) = 256 adapter numbers against 4,096.
    """
    r, out = np.random.default_rng(seed), {}
    for n in names if rank else ():
        W = net["p"][n]
        out[f"{n}.down"] = (r.normal(size=(W.shape[0], rank)) / np.sqrt(rank)).astype(W.dtype)
        out[f"{n}.up"] = np.zeros((rank, W.shape[1]), W.dtype)
    return out


def lora_merge(net, adapters) -> dict:
    """The network with its correction slips worked into the pages.

    🗣️ Plain: read the page with the slip applied. The original stays as it was.
    💻 Developer: W + down @ up for every adapted table; any other name in adapters (O, o) replaces the table. Returns a new net dict
    that shares the untouched arrays. O(a·b·r) per table.
    🔬 Technical: h(W + down·up) = hW + (h·down)·up, so merged and unmerged networks compute the same function up to rounding error.

    Hand-derived: W = I₂, down = (1, 2)ᵀ, up = (3, 0): W + down·up = [[4, 0], [6, 1]].
    """
    p = dict(net["p"])
    for k, v in adapters.items():
        if k.endswith(".down"):
            n = k[:-5]
            p[n] = net["p"][n] + v @ adapters[f"{n}.up"]
        elif not k.endswith(".up"):
            p[k] = v
    return dict(net, p=p)


def lora_fit(net, X, Y, X_val, Y_val, names, rank: int, extra=("O", "o"), start=None, steps: int = 300, batch: int = 64,
             lr: float = 0.003, clip: float = 1.0, checks: int = 10, seed: int = SEED) -> dict:
    """Train only the adapters (and the `extra` tables); the network they are pinned to stays frozen.

    🗣️ Plain: show it a handful of notes, correct the slips, never the pages, and keep the version that did best on held-back notes.
    💻 Developer: the schedule of transformer_fit: Adam, 5% warm-up, half cosine to 0, slopes clipped to length `clip`, `checks` looks at
    (X_val, Y_val). Pass a rounded net for QLoRA. start = adapters to begin from (default lora_init). Returns {'net' (merged),
    'adapters', 'loss', 'val', 'best' (step kept)}. This code builds each table's full slope G and multiplies it down, so training
    here saves no memory; a library keeps only the two small slopes.
    🔬 Technical: with G = ∂L/∂W at W + down·up, ∂L/∂down = G upᵀ and ∂L/∂up = downᵀ G. The problem in (down, up) is not convex even
    when L is convex in W.

    Hand-derived: rank 0 trains O and o only; steps = 0 returns the start; every table of the net passed in is unchanged.
    """
    new = lambda: {k: v.copy() for k, v in (lora_init(net, names, rank, seed) if start is None else start).items()}
    a = new()
    a.update({k: net["p"][k].copy() for k in extra if k not in a})
    keys, state, rng = list(a), {}, np.random.default_rng(seed)
    want = tuple(extra) + (tuple(names) if rank else ())
    held = lambda: float(np.nanmean(transformer_word_loss(lora_merge(net, a), X_val, Y_val)))
    marks = {round(i * steps / checks) for i in range(1, checks + 1)} - {0}
    val, loss, best, kept, order = [held()], [], 0, {k: v.copy() for k, v in a.items()}, np.empty(0, int)
    for i in range(steps):
        if len(order) < min(batch, len(X)):
            order = np.concatenate([order, rng.permutation(len(X))])
        idx, order = order[:batch], order[batch:]
        long = int((X[idx] > 0).sum(1).max())
        g = transformer_loss_grad(lora_merge(net, a), X[idx, :long], Y[idx, :long], train=want)
        G = g["grads"]
        d = [G[k[:-5]] @ a[k[:-5] + ".up"].T if k.endswith(".down") else a[k[:-3] + ".down"].T @ G[k[:-3]] if k.endswith(".up") else G[k]
             for k in keys]
        size = np.sqrt(sum(float((x * x).sum()) for x in d))
        rate = lr * min(1.0, (i + 1) / max(1, int(0.05 * steps))) * 0.5 * (1 + np.cos(np.pi * i / steps))
        adam_step([a[k] for k in keys], [x * min(1.0, clip / (size + 1e-12)) for x in d], state, rate)
        loss.append(g["loss"])
        if i + 1 in marks:
            val.append(held())
            if val[-1] < min(val[:-1]):
                best, kept = i + 1, {k: v.copy() for k, v in a.items()}
    return {"net": lora_merge(net, kept), "adapters": kept, "loss": np.array(loss), "val": np.array(val), "best": best}


def grid_levels(bits: int, kind: str = "nf") -> np.ndarray:
    """The few values a rounded weight may take, before scaling: at most 2^bits numbers from −1 to 1.

    🗣️ Plain: the marks on a ruler. An even ruler spaces them equally; a normal ruler puts more marks near 0, where most weights lie.
    💻 Developer: kind 'even': k/m for k = −m..m, m = 2^(bits−1) − 1 (one code unused); 'nf': 2^bits normal quantiles, 0 included, divided
    by the largest, as in the bitsandbytes library's NF4. Sorted. bits ≥ 2.
    🔬 Technical: 'nf' takes Φ⁻¹ at evenly spaced probabilities, so weights drawn from a normal law scaled to the grid would use the codes about
    equally often. That is not the grid of least mean squared error.

    Hand-derived: 'even' with 3 bits: −1, −2/3, −1/3, 0, 1/3, 2/3, 1. 'nf' with 4 bits, from NF4's published table: −1, −0.6962, …, 0, 0.0796, …, 1.
    """
    if bits < 2:
        raise ValueError("bits must be at least 2")
    if kind == "even":
        m = 2 ** (bits - 1) - 1
        return np.arange(-m, m + 1) / m
    if kind != "nf":
        raise ValueError(f"unknown kind {kind!r}")
    half = 2 ** (bits - 1)
    top = 0.5 * ((1 - 1 / (4 * half)) + (1 - 1 / (4 * half - 2)))
    up, down = _normal.ppf(np.linspace(top, 0.5, half + 1)[:-1]), -_normal.ppf(np.linspace(top, 0.5, half)[:-1])
    g = np.sort(np.concatenate([up, [0.0], down]))
    return g / g.max()


def quantise(W, bits: int, kind: str = "nf", block: int = 64) -> dict:
    """Round a table to a few bits a weight: one scale per block, and a short code for each weight.

    🗣️ Plain: for each short run of weights, note the largest, then write every weight as the nearest mark on a ruler of that length.
    💻 Developer: W is read row by row in runs of `block` (the last may be short). Returns {'packed' (bytes, the codes packed end to end),
    'scale' (one float32 per block), 'shape', 'bits', 'kind', 'block', 'bytes' = packed + scales}. O(weights · 2^bits).
    🔬 Technical: s_b = max|w| in block b; code = argmin_j |w/s_b − g_j|. The error per weight is at most s_b · (widest gap)/2, so one large
    weight coarsens its whole block.

    Hand-derived: (0.9, −0.3, 0.1, 0) at 3 even bits, one block: scale 0.9, codes 6, 2, 3, 3 → back to 0.9, −0.3, 0, 0; 12 bits pack
    into 2 bytes, plus 4 for the scale.
    """
    W, g = np.asarray(W), grid_levels(bits, kind)
    w, block = W.ravel().astype(float), min(block, W.size)
    scale = np.maximum.reduceat(np.abs(w), np.arange(0, len(w), block)).astype(np.float32)
    x = w / np.where(scale > 0, scale, 1).repeat(block)[:len(w)]
    code = np.abs(x[:, None] - g).argmin(1).astype(np.uint8)
    packed = np.packbits(np.unpackbits(code[:, None], axis=1)[:, -bits:].ravel())
    return {"packed": packed, "scale": scale, "shape": W.shape, "bits": bits, "kind": kind, "block": block, "bytes": packed.nbytes + scale.nbytes}


def dequantise(q) -> np.ndarray:
    """Turn the codes back into weights: mark on the ruler times the ruler's length.

    🗣️ Plain: read each mark off its ruler. What was lost in rounding does not come back.
    💻 Developer: unpacks q['packed'] and returns float32 of q['shape']. O(weights).
    🔬 Technical: ŵ = s_b · g_code. quantise(dequantise(q)) gives the same table when every block's largest weight sits on an end of the
    grid, which holds because both grids run from −1 to 1.

    Hand-derived: the example of quantise comes back as (0.9, −0.3, 0, 0).
    """
    n, b = int(np.prod(q["shape"])), q["bits"]
    code = np.unpackbits(q["packed"])[:n * b].reshape(n, b) @ (1 << np.arange(b)[::-1])
    return (grid_levels(b, q["kind"])[code] * q["scale"].repeat(q["block"])[:n]).astype(np.float32).reshape(q["shape"])


def quantise_net(net, bits: int, kind: str = "nf", block: int = 64, skip=("O", "o")) -> dict:
    """Round every weight table of a network and say how many bytes it now takes.

    🗣️ Plain: round the whole manual, page by page, except the pages named in skip.
    💻 Developer: two-dimensional tables not in skip are rounded; norms, offsets and skipped tables stay at 32 bits. bits = 32 rounds
    nothing. Returns {'net' (weights turned back to float32), 'bytes'}.
    🔬 Technical: post-training quantisation with no calibration data: each weight goes to its nearest grid point, whatever its effect on
    the loss.

    Hand-derived: a 64 × 64 table takes 16,384 bytes at 32 bits; at 4 bits in blocks of 64, 2,048 + 64·4 = 2,304.
    """
    p, total = {}, 0
    for k, v in net["p"].items():
        if v.ndim < 2 or k in skip or bits == 32:
            p[k], total = v, total + 4 * v.size
        else:
            q = quantise(v, bits, kind, block)
            p[k], total = dequantise(q), total + q["bytes"]
    return {"net": dict(net, p=p), "bytes": int(total)}
