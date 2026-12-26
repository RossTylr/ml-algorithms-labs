"""shared.methods.jepa — joint-embedding predictive architectures (19.05.01, I-JEPA & V-JEPA) from scratch in NumPy:
hide a block of a patch, and from the rest predict not the hidden pixels but how a slowly moving copy of the encoder
describes them.

A patch (16 × 16 pixels) is cut into a grid of tokens (4 × 4 tokens of 4 × 4 pixels). In each training step every
patch gets one hidden block of block × block tokens (the target); the other tokens are the context. The encoder reads
the context (hidden pixels set to 0, plus a 0/1 channel saying which pixels it can see) and writes dim numbers per
token. The predictor reads the context tokens' numbers and the target block's position and writes dim numbers for every
token; only the target tokens are scored. The answer key comes from the target encoder, an exponential moving average
of the encoder, reading the whole patch; each token's dim numbers are layer-normalised and carry no gradient. The pixel
arm (target="pixels") is the same network, with the hidden block's standardised pixels as the answer key instead.

Conventions. Patches (n, H, W) are flattened row-major, centred on the training patches' per-pixel mean and divided by
their overall SD ('mean', 'scale'). Tokens are numbered row-major over the token grid. Layers are autoencoders' [W, b]
lists (tanh between layers, linear at the end). Optimiser: autoencoders.adam_step.
"""
from __future__ import annotations

import copy

import numpy as np

from .autoencoders import _backward, _forward, _layers, adam_step

__all__ = ["block_masks", "pixel_mask", "to_tokens", "layer_norm", "jepa_loss", "ema_update", "jepa_fit",
           "jepa_encode", "jepa_predict"]

SEED = 42


def block_masks(n: int, grid: int = 4, block: int = 2, rng=None, corner=None) -> tuple[np.ndarray, np.ndarray]:
    """One hidden square block of tokens per patch, and the context: every other token.

    🗣️ Plain: lay a 4 × 4 grid over each patch and cover one 2 × 2 square of it with a card. The covered square is
    what the network must describe; the uncovered squares are what it may look at.
    💻 Developer: corner (n, 2) top-left (row, column) of each block, drawn uniformly from 0 … grid − block by rng
    when not given. target[i, r·grid + c] = 1 inside the block; context = 1 − target. Returns (context, target), both
    (n, grid²) floats. O(n·grid²).
    🔬 Technical: I-JEPA samples four target blocks (scale 0.15–0.2, aspect 0.75–1.5) and one context block (scale
    0.85–1.0) with the targets removed (Assran et al. 2023); here one square target and its complement.

    Hand-derived: grid 3, block 2, corner (1, 0): tokens 3, 4, 6, 7 are hidden, so target = [0,0,0,1,1,0,1,1,0] and
    context = [1,1,1,0,0,1,0,0,1].
    """
    if corner is None:
        rng = rng if rng is not None else np.random.default_rng(SEED)
        corner = rng.integers(0, grid - block + 1, size=(n, 2))
    corner = np.asarray(corner, int).reshape(n, 2)
    rr, cc = np.divmod(np.arange(grid * grid), grid)
    inside = ((rr[None] >= corner[:, :1]) & (rr[None] < corner[:, :1] + block)
              & (cc[None] >= corner[:, 1:]) & (cc[None] < corner[:, 1:] + block))
    target = inside.astype(float)
    return 1.0 - target, target


def pixel_mask(token_mask, tok: int = 4) -> np.ndarray:
    """A token mask spread back onto pixels: each token's 0 or 1 copied to its tok × tok pixels, flattened row-major.

    🗣️ Plain: turn "which squares are covered" into "which pixels are covered".
    💻 Developer: token_mask (n, g²) → (n, g, g) → np.kron with ones((tok, tok)) per patch → (n, (g·tok)²).
    O(n·pixels).
    🔬 Technical: M_pix[i, (r·tok + a)·g·tok + c·tok + b] = M_tok[i, r·g + c] for a, b in 0 … tok − 1.

    Hand-derived: grid 2, tok 2, token mask [1, 0, 0, 0] → the 4 × 4 pixel mask with only its top-left 2 × 2 set:
    [1,1,0,0, 1,1,0,0, 0,0,0,0, 0,0,0,0].
    """
    M = np.asarray(token_mask, float)
    g = int(round(np.sqrt(M.shape[1])))
    P = np.repeat(np.repeat(M.reshape(len(M), g, g), tok, axis=1), tok, axis=2)
    return P.reshape(len(M), -1)


def to_tokens(F, tok: int = 4) -> np.ndarray:
    """Flattened patches regrouped by token: (n, pixels) → (n, tokens, tok²), tokens row-major, pixels row-major
    within each token.

    🗣️ Plain: cut each patch into its squares and list each square's pixels together, so a square's pixels can be
    compared with the network's guess for that square.
    💻 Developer: reshape (n, g, tok, g, tok) → transpose (0, 1, 3, 2, 4) → (n, g², tok²). O(n·pixels).
    🔬 Technical: the inverse of laying the tokens back on the grid; pixel_mask(m)[i] read through to_tokens is m[i]
    repeated tok² times per token.

    Hand-derived: one 4 × 4 patch 0 … 15 (row-major), tok 2: tokens [0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13],
    [10, 11, 14, 15].
    """
    F = np.asarray(F, float)
    n, side = len(F), int(round(np.sqrt(F.shape[1])))
    g = side // tok
    return F.reshape(n, g, tok, g, tok).transpose(0, 1, 3, 2, 4).reshape(n, g * g, tok * tok)


def layer_norm(Z, eps: float = 1e-6) -> np.ndarray:
    """Each token's numbers centred on their own mean and divided by their own SD (no learnt scale or shift).

    🗣️ Plain: put every token's description on the same footing, so the answer key cannot be made easier by
    shrinking every number towards 0.
    💻 Developer: (Z − mean over the last axis)/√(var over the last axis + eps). O(Z.size).
    🔬 Technical: I-JEPA layer-normalises the target encoder's output over the feature dimension before the loss
    (Assran et al. 2023, official code). It removes scale collapse; it does not remove a constant output.

    Hand-derived: [1, 3] → mean 2, var 1 → [−1, 1] (to eps); [2, 2] → [0, 0].
    """
    Z = np.asarray(Z, float)
    mu = Z.mean(-1, keepdims=True)
    return (Z - mu) / np.sqrt(Z.var(-1, keepdims=True) + eps)


def jepa_loss(P, Z, target) -> dict:
    """The I-JEPA loss: mean squared gap between the predictor's numbers and the answer key, over hidden tokens only.

    🗣️ Plain: for each covered square, how far the guessed description is from the description the slow copy wrote
    when it saw the whole patch, squared and averaged. Uncovered squares are not marked.
    💻 Developer: P, Z (n, T, d); target (n, T) of 0/1. k = d·Σ target. loss = Σ target·(P − Z)²/k; dP = 2·target·(P −
    Z)/k; no gradient to Z. Returns {"loss", "dP", "per_patch" (each patch's mean over its hidden tokens and numbers)}.
    O(n·T·d).
    🔬 Technical: (1/|B|) Σ_{j∈B} ‖ŝ_y(j) − s_y(j)‖², the loss of Assran et al. (2023), averaged here over numbers as
    well as tokens, and over the batch.

    Hand-derived: n 1, T 2, d 1, P = [[1], [3]], Z = [[0], [0]], target [0, 1]: only token 2 counts, loss = 3² = 9,
    dP = [[0], [6]].
    """
    P, Z, t = np.asarray(P, float), np.asarray(Z, float), np.asarray(target, float)[..., None]
    k = P.shape[-1] * t.sum()
    sq = t * (P - Z) ** 2
    return {"loss": float(sq.sum() / k), "dP": 2 * t * (P - Z) / k,
            "per_patch": sq.sum((1, 2)) / (P.shape[-1] * t.sum((1, 2)))}


def ema_update(target_params, online_params, momentum: float) -> list:
    """The target encoder's step: every weight moves a share 1 − momentum of the way to the encoder's weight.

    🗣️ Plain: the copy that writes the answer key learns slowly, by following the student a small step at a time,
    so the key does not jump about while the student is aiming at it.
    💻 Developer: for each pair, t ← momentum·t + (1 − momentum)·o, in place. Returns target_params. O(weights).
    🔬 Technical: ξ ← m·ξ + (1 − m)·θ (Grill et al. 2020; Assran et al. 2023 raise m from 0.996 to 1). With m = 1
    the target never moves; with m = 0 it is the encoder itself, still with no gradient through the key.

    Hand-derived: t = [1.0], o = [3.0], m = 0.75 → 0.75·1 + 0.25·3 = 1.5; a second step → 0.75·1.5 + 0.75 = 1.875.
    """
    for t, o in zip(target_params, online_params):
        t *= momentum
        t += (1 - momentum) * o
    return target_params


def _std(m, X):
    F = np.asarray(X, float).reshape(len(X), -1)
    return (F - m["mean"]) / m["scale"]


def _flat(blocks):
    return [x for L in blocks for layer in L for x in layer]


def _encode(enc, Xs, pm):
    acts = _forward(enc, np.hstack([Xs * pm, pm]))
    return acts, acts[-1]


def jepa_fit(X, target: str = "embedding", steps: int = 3000, batch: int = 128, lr: float = 1e-3, dim: int = 8,
             hidden: int = 128, tok: int = 4, block: int = 2, momentum: float = 0.996, momentum_end: float = 1.0,
             snapshots=(), seed: int = SEED) -> dict:
    """Train an encoder on unlabelled patches by masked block prediction: in embedding space (I-JEPA) or in pixels.

    🗣️ Plain: cover one square of each patch. The student reads the rest and must say how the slowly learning copy,
    which saw the whole patch, described the covered square (embedding), or must redraw its pixels (pixels). No label
    is used.
    💻 Developer: enc [2·pixels → hidden → T·dim], pred [T·dim + T → hidden → T·out] (out = dim, or tok² for
    pixels), LeCun starts from default_rng(seed); batches and blocks from default_rng(seed + 1). Each step: B patches,
    context, hidden = block_masks(B); H = enc([x̃·pm, pm]) with non-context tokens set to 0; P = pred([H, hidden]);
    key Z = layer_norm(tgt(x̃, all visible)) (embedding) or to_tokens(x̃) (pixels); jepa_loss(P, Z, hidden); back
    through pred and enc; Adam (lr); ema_update(tgt, enc, mₜ) (embedding only; tgt starts as a copy of enc), mₜ
    rising linearly from momentum at the first step to momentum_end at the last. steps = 0 returns the untrained
    network. "snap": {s: copy of the encoders after s steps} for each s in snapshots (0 = before training). Returns m
    with "enc", "pred", "tgt" (embedding), "snap" and "hist": per-step
    "loss" and "spread" (mean SD over the batch of the layer-normalised whole-patch token numbers of tgt, or enc for
    pixels: 0 means every patch described alike, collapse; independent descriptions give about 1).
    O(steps·B·(pixels·hidden + T·dim·hidden)) time; memory the weights, Adam's two running averages, the target copy
    and one batch of activations.
    🔬 Technical: Assran et al. (2023) I-JEPA: the loss above, stop-gradient on s_y, an EMA target encoder whose
    momentum rises from 0.996 to 1, and the key layer-normalised (as in the authors' code).
    Departures, all fixed here: dense two-layer encoder and predictor instead of ViTs (each token's numbers may depend
    on every visible pixel, as with attention, but nothing is shared between positions); one square target block, not
    four; Adam without weight decay or a learning-rate schedule. The pixel arm keeps every one of these and
    changes only the answer key, in the spirit of He et al. (2022), MAE. Collapse (a constant description) minimises
    the embedding loss; only the moving average and the predictor stand against it, and the objective is non-convex,
    so no convergence is claimed.

    Hand-derived: steps = 0 gives enc shapes (2·pixels, hidden), (hidden, T·dim), pred (T·dim + T, hidden), (hidden,
    T·dim), tgt equal to enc, 'mean' the per-pixel mean of X and 'scale' its overall SD; the same seed gives the same
    network twice.
    """
    X = np.asarray(X, float)
    F = X.reshape(len(X), -1)
    npix = F.shape[1]
    g = int(round(np.sqrt(npix))) // tok
    T, out = g * g, (dim if target == "embedding" else tok * tok)
    rng0 = np.random.default_rng(seed)
    m = {"target": target, "tok": tok, "dim": dim, "block": block, "grid": g, "mean": F.mean(0), "scale": F.std(),
         "enc": _layers([2 * npix, hidden, T * dim], rng0), "pred": _layers([T * dim + T, hidden, T * out], rng0)}
    if target == "embedding":
        m["tgt"] = copy.deepcopy(m["enc"])
    rng = np.random.default_rng(seed + 1)
    params, state, hist = _flat([m["enc"], m["pred"]]), {}, {"loss": [], "spread": []}
    ones, keep = np.ones((batch, npix)), ("enc", "tgt", "pred")
    m["snap"] = {0: copy.deepcopy({k: m[k] for k in keep if k in m})} if 0 in snapshots else {}
    for step in range(steps):
        Xs = _std(m, X[rng.choice(len(X), batch, replace=False)])
        ctx, hid = block_masks(batch, g, block, rng)
        a_e, H = _encode(m["enc"], Xs, pixel_mask(ctx, tok))
        crep = np.repeat(ctx, dim, axis=1)
        a_p = _forward(m["pred"], np.hstack([H * crep, hid]))
        whole = _encode(m["tgt"] if target == "embedding" else m["enc"], Xs, ones)[1]
        Zw = layer_norm(whole.reshape(batch, T, dim))
        Z = Zw if target == "embedding" else to_tokens(Xs, tok)
        r = jepa_loss(a_p[-1].reshape(batch, T, out), Z, hid)
        g_p, d_in = _backward(m["pred"], a_p, r["dP"].reshape(batch, -1))
        g_e, _ = _backward(m["enc"], a_e, d_in[:, :T * dim] * crep)
        adam_step(params, [x for gg in g_e + g_p for x in gg], state, lr)
        if target == "embedding":
            ema_update(_flat([m["tgt"]]), _flat([m["enc"]]), momentum + (momentum_end - momentum) * step / max(steps - 1, 1))
        hist["loss"].append(r["loss"])
        hist["spread"].append(float(Zw.std(0).mean()))
        if step + 1 in snapshots:
            m["snap"][step + 1] = copy.deepcopy({k: m[k] for k in keep if k in m})
    m["hist"] = {k: np.array(v, float) for k, v in hist.items()}
    return m


def jepa_encode(m, X, which: str = "target", pool: str | None = "mean") -> np.ndarray:
    """Each whole patch's description: the target encoder's (or the encoder's) numbers per token, averaged over
    tokens by default.

    🗣️ Plain: after training, show the network the whole patch, nothing covered, and keep the numbers it writes. A
    lesion classifier is then fitted to these numbers instead of to the pixels.
    💻 Developer: H = enc_or_tgt([x̃, 1]) → (n, T, dim); pool "mean" → (n, dim), None → (n, T·dim). which "target"
    uses tgt when the model has one (embedding arm), else enc. O(n·pixels·hidden).
    🔬 Technical: I-JEPA's linear probe reads the average-pooled output of the target encoder (Assran et al. 2023);
    the raw output, before the layer norm used for the key. pool None keeps where each number came from.

    Hand-derived: for an untrained m (steps = 0) the target and encoder outputs are equal, and pool "mean" equals the
    token mean of pool None reshaped to (n, T, dim).
    """
    enc = m["tgt"] if which == "target" and "tgt" in m else m["enc"]
    Xs = _std(m, X)
    H = _encode(enc, Xs, np.ones_like(Xs))[1].reshape(len(Xs), m["grid"] ** 2, m["dim"])
    return H.mean(1) if pool == "mean" else H.reshape(len(Xs), -1)


def jepa_predict(m, X, context, target) -> dict:
    """The predictor's guess for every token from the context alone, beside the answer key it was trained against.

    🗣️ Plain: cover the chosen square, let the trained student guess its description from the rest, and lay the
    guess next to what the slow copy writes when it sees the square.
    💻 Developer: as one jepa_fit step without the update: P = pred([enc([x̃·pm, pm])·ctx, target]) → (n, T, out);
    Z = layer_norm(tgt(x̃)) (embedding) or to_tokens(x̃) (pixels). Returns {"pred": P, "key": Z, "loss":
    jepa_loss(P, Z, target)["per_patch"]}. O(n·(pixels + T·dim)·hidden).
    🔬 Technical: ŝ_y = g_φ(s_x, positions of the target) and s_y = LN(f_ξ̄(y)), the two sides of Assran et al.'s
    loss, evaluated with fixed weights.

    Hand-derived: for an untrained embedding m, key = layer_norm(jepa_encode(m, X, pool=None)) token by token and
    "loss" = jepa_loss(pred, key, target)["per_patch"]; for the pixel arm, key = to_tokens of the standardised pixels.
    """
    Xs = _std(m, X)
    n, T, d, tok = len(Xs), m["grid"] ** 2, m["dim"], m["tok"]
    out = d if m["target"] == "embedding" else tok * tok
    ctx, tgt = np.asarray(context, float), np.asarray(target, float)
    H = _encode(m["enc"], Xs, pixel_mask(ctx, tok))[1]
    P = _forward(m["pred"], np.hstack([H * np.repeat(ctx, d, axis=1), tgt]))[-1].reshape(n, T, out)
    if m["target"] == "embedding":
        Z = layer_norm(_encode(m["tgt"], Xs, np.ones_like(Xs))[1].reshape(n, T, d))
    else:
        Z = to_tokens(Xs, tok)
    return {"pred": P, "key": Z, "loss": jepa_loss(P, Z, tgt)["per_patch"]}
