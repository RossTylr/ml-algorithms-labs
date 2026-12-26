"""shared.methods.convnext — the changes that took a residual CNN to ConvNeXt (Liu et al. 2022), from scratch in NumPy
(module 16, Beyond Classification, 16.03.03): a patchify stem that cuts the patch into non-overlapping squares, as a
vision transformer does; depthwise convolutions, one stencil per channel, that mix positions but not channels, as
attention mixes tokens; an inverted bottleneck, a pointwise layer that widens the channels four-fold and one that
narrows them back, as a transformer's MLP does; larger stencils; GELU for ReLU; and layer normalisation over the
channels at each position. A network is built from a list of layer names, so each rung of an ablation ladder differs
from the last by the entries that changed.

Conventions. X is patches × rows × columns (one channel), y is 0/1. Maps are channels last, (n, H, W, C). A network is a
dict: 'stem', ('conv', k), a same-padded k × k convolution from 1 to width channels, or ('patch', p), non-overlapping
p × p squares, each one position of width channels (stride p); 'block', a tuple of layers: ('conv', k), a same-padded
k × k convolution across channels; ('dw', k), depthwise k × k, same-padded; ('pw', m), pointwise (1 × 1) to m·width
channels; ('relu',); ('gelu',); ('ln',), layer normalisation over the channels at each position; 'blocks', how many
times the block repeats, each as h ← h + block(h) (so the block must end at width channels); 'S' the stem's and 'P'
(one list of layer dicts per block) the blocks' weights; 'w', 'b' the head: z = w · (mean of h over positions) + b,
p = σ(z). No batch normalisation, layer scale or stochastic depth.

Cost: products with weights per patch: convolution H·W·C_in·C_out·k², depthwise H·W·C·k², pointwise H·W·C_in·C_out,
patchify (H/p)·(W/p)·C·p² = H·W·C (cnx_cost counts them). Memory: a convolution keeps its unrolled windows,
O(n·H·W·C·k²); depthwise, pointwise, activation and norm layers keep only their input. Backward about twice the
forward."""
from __future__ import annotations

import copy

import numpy as np
from scipy.special import erf

from .architectures import _conv, _conv_back
from .autoencoders import adam_step

__all__ = ["gelu", "layer_norm", "depthwise_same", "patchify", "cnx_init", "cnx_forward", "cnx_predict_proba",
           "cnx_loss_grad", "cnx_fit", "cnx_cost"]

SEED = 42
EPS = 1e-6
RESNET_BLOCK = (("relu",), ("conv", 3), ("relu",), ("conv", 3))
CONVNEXT_BLOCK = (("dw", 7), ("ln",), ("pw", 4), ("gelu",), ("pw", 1))


def _sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def _Phi(x):
    return 0.5 * (1.0 + erf(np.asarray(x, float) / np.sqrt(2.0)))


def gelu(x) -> np.ndarray:
    """GELU, the activation of BERT, GPT and ConvNeXt: each number times the chance a bell-curve draw falls below it.

    🗣️ Plain: ReLU sets every negative number to zero and passes every positive one unchanged. GELU does the same job
    softly: a large positive number passes almost unchanged, a large negative one becomes almost zero, and near zero
    each number is shrunk by the chance that a draw from a bell curve falls below it, so a slightly negative number
    comes out slightly negative instead of exactly zero.
    💻 Developer: gelu(x) = x·Φ(x) = 0.5·x·(1 + erf(x/√2)), elementwise; its slope is Φ(x) + x·φ(x). O(size).
    🔬 Technical: Hendrycks and Gimpel (2016): x·Φ(x) = E[x·m], m ~ Bernoulli(Φ(x)). Smooth everywhere, not
    monotone: its least value is about −0.170, near x = −0.752. Exact (erf) form, not the tanh approximation.

    Hand-derived: gelu(0) = 0; gelu(1) = Φ(1) = 0.841345; gelu(−1) = −Φ(−1) = −0.158655; gelu(3) = 3·0.998650 =
    2.995950.
    """
    x = np.asarray(x, float)
    return x * _Phi(x)


def _gelu_slope(x):
    return _Phi(x) + x * np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)


def _ln(X, g, b, eps=EPS):
    mu = X.mean(-1, keepdims=True)
    inv = 1.0 / np.sqrt(X.var(-1, keepdims=True) + eps)
    xh = (X - mu) * inv
    return xh * g + b, (xh, inv)


def layer_norm(X, g=1.0, b=0.0, eps: float = EPS) -> np.ndarray:
    """Layer normalisation over the last axis: at each position, centre the channels on 0 and scale them to spread 1.

    🗣️ Plain: at each spot of the picture the network holds a short list of numbers, one per channel. Layer
    normalisation takes that one list, subtracts its average and divides by its spread, so every spot's list has
    average 0 and spread 1 whatever the brightness there; two learnt numbers per channel then stretch and shift it
    back. It looks at one patch at a time, unlike batch normalisation, which averages over the patches in a batch.
    💻 Developer: X (..., C); μ, σ² over the last axis; returns g·(X − μ)/√(σ² + eps) + b, same shape. g, b scalars or
    (C,). O(size).
    🔬 Technical: Ba, Kiros and Hinton (2016); ConvNeXt normalises the C channels at each position (Liu et al. 2022,
    eps 1e-6). The output does not change if the C numbers at a position are all multiplied by a > 0 or all shifted by
    the same amount (up to eps).

    Hand-derived: [1, 2, 3]: μ = 2, σ² = 2/3, so [−1.224744, 0, 1.224744]; with g = 2, b = 1: [−1.449489, 1, 3.449489];
    [10, 20, 30] gives the same as [1, 2, 3].
    """
    return _ln(np.asarray(X, float), np.asarray(g, float), np.asarray(b, float), eps)[0]


def _dw(Xp, K, c, H, W):
    """Depthwise same-padded convolution, channels last: Xp (n, H + k − 1, W + k − 1, C), K (C, k, k) → (n, H, W, C)."""
    k = K.shape[-1]
    Z = np.zeros(Xp.shape[:1] + (H, W) + Xp.shape[-1:])
    for a in range(k):
        for b in range(k):
            Z += Xp[:, a:a + H, b:b + W, :] * K[:, a, b]
    return Z + c


def depthwise_same(X, K, c=None) -> np.ndarray:
    """Slide one stencil over each channel of its own, with a border of zeros: positions mix, channels do not.

    🗣️ Plain: an ordinary convolution lays each stencil over every channel at once and adds the answers, so it mixes
    positions and channels together. A depthwise convolution gives each channel its own stencil and keeps the channels
    apart, as each nurse on a ward round looks along their own row of beds; mixing the channels is left to a later
    pointwise layer, which looks at one position only. That split is how ConvNeXt copies a transformer, whose
    attention mixes positions and whose MLP mixes channels.
    💻 Developer: X (n, H, W) or (n, C, H, W); K (C, k, k), k odd; c (C,) or None. Pads k // 2 zeros; for each of
    the k² offsets adds the shifted map times that offset's weight. Returns (n, C, H, W). O(n·H·W·C·k²) time,
    C·k² weights against C²·k² for a full convolution.
    🔬 Technical: out[i, ch] = X[i, ch] ⋆ K[ch] + c[ch], cross-correlation with zero padding (k − 1)/2: a full
    convolution whose filter bank is zero off the channel diagonal (Chollet 2017; Liu et al. 2022 use k = 7).

    Hand-derived: the 3 × 3 box (every weight 1/9) on a 3 × 3 patch of ones gives corners 4/9, edges 6/9, centre 1,
    as conv_same does. Two channels with stencils centre 1 and centre 2: channel 0 comes out as it went in, channel 1
    doubled, and neither picks up the other.
    """
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 3 else X
    K = np.asarray(K, float)
    if K.ndim != 3 or K.shape[0] != X.shape[1] or K.shape[-1] % 2 == 0:
        raise ValueError("depthwise stencils need one (k, k) stencil per channel, k odd")
    p = K.shape[-1] // 2
    Xl = X.transpose(0, 2, 3, 1)
    Z = _dw(np.pad(Xl, ((0, 0), (p, p), (p, p), (0, 0))), K, 0.0 if c is None else np.asarray(c, float), *Xl.shape[1:3])
    return Z.transpose(0, 3, 1, 2)


def _patches(X, p):
    n, H, W = X.shape
    return X.reshape(n, H // p, p, W // p, p).transpose(0, 1, 3, 2, 4).reshape(n, H // p, W // p, p * p)


def patchify(X, K, c=None) -> np.ndarray:
    """Cut each patch into non-overlapping p × p squares and turn each square into one position of C channels.

    🗣️ Plain: instead of sliding a stencil one pixel at a time, cut the picture into tiles, like a map's grid
    squares, and describe each tile by a few numbers. A 16 × 16 patch cut into 2 × 2 tiles becomes an 8 × 8 picture,
    a quarter of the positions for every later layer to work on. A vision transformer starts the same way.
    💻 Developer: X (n, H, W), H and W divisible by p; K (C, p, p); c (C,) or None. Reshape to (n, H/p, W/p, p²), one
    matrix product. Returns (n, C, H/p, W/p). O(n·H·W·C): every pixel is used once per channel.
    🔬 Technical: a convolution with kernel p and stride p (Dosovitskiy et al. 2021's patch embedding; Liu et al. 2022
    use p = 4). Unlike a stride-1 stem it is equivariant only to shifts by multiples of p.

    Hand-derived: X = 0, 1, …, 15 as a 4 × 4 patch, K = one 2 × 2 stencil of ones: [[10, 18], [42, 50]], the sums of
    the four tiles.
    """
    X = np.asarray(X, float)
    K = np.asarray(K, float)
    p = K.shape[-1]
    if X.ndim != 3 or X.shape[1] % p or X.shape[2] % p or K.shape[-2] != p:
        raise ValueError("patches need sides divisible by the square stencil's side")
    Z = _patches(X, p) @ K.reshape(len(K), -1).T + (0.0 if c is None else np.asarray(c, float))
    return Z.transpose(0, 3, 1, 2)


def _layer_init(spec, C, width, rng):
    kind = spec[0]
    if kind == "conv":
        k = spec[1]
        return {"K": rng.normal(0, np.sqrt(2 / (C * k * k)), (C, C, k, k)), "c": np.zeros(C)}, C
    if kind == "dw":
        k = spec[1]
        return {"K": rng.normal(0, np.sqrt(2 / (k * k)), (C, k, k)), "c": np.zeros(C)}, C
    if kind == "pw":
        F = int(spec[1] * width)
        return {"W": rng.normal(0, np.sqrt(2 / C), (C, F)), "c": np.zeros(F)}, F
    if kind == "ln":
        return {"g": np.ones(C), "b": np.zeros(C)}, C
    if kind in ("relu", "gelu"):
        return {}, C
    raise ValueError(f"unknown layer {spec!r}")


def cnx_init(stem=("conv", 3), block=RESNET_BLOCK, blocks: int = 2, width: int = 8, seed: int = SEED) -> dict:
    """A fresh network: a stem, `blocks` residual blocks of the layers listed, and an average-and-weigh head.

    🗣️ Plain: every stencil and weight starts as random numbers, drawn so that a signal keeps about the same size
    through each layer; norm layers start as "leave unchanged". The list of layer names is the recipe: the same
    function builds a ResNet-style network or a ConvNeXt-style one, depending on the list.
    💻 Developer: stem ('conv', k) or ('patch', p); block a tuple of ('conv', k) · ('dw', k) · ('pw', m) · ('relu',) ·
    ('gelu',) · ('ln',). Weights N(0, 2/fan-in) (He et al. 2015), fan-in C·k² (conv), k² (dw), C (pw), p² (patch);
    biases 0; ln g = 1, b = 0; head w uniform on ±√(6/(width + 1)), b = 0. default_rng(seed). O(weights).
    🔬 Technical: residual h_{l} = h_{l−1} + B(h_{l−1}), so the block must return width channels. Liu et al. (2022)
    draw truncated normals of SD 0.02 and scale each block's output by a learnt γ starting at 10⁻⁶ (layer scale); here
    He's rule and no γ, the same for every rung.

    Hand-derived: stem ('patch', 2), block ('dw', 7) · ('ln',) · ('pw', 4) · ('gelu',) · ('pw', 1), 1 block, width 8:
    stem 32 + 8, dw 392 + 8, ln 16, pw 256 + 32, pw 256 + 8, head 9: 1,017 weights. Stem ('conv', 3), the ResNet
    block, 1 block, width 4: 40 + 148 + 148 + 5 = 341, as architectures.stack_init(1, 4). A block that ends at 2·width
    channels raises ValueError.
    """
    rng = np.random.default_rng(seed)
    kind, k = stem
    if kind == "conv":
        S = {"K": rng.normal(0, np.sqrt(2 / (k * k)), (width, 1, k, k)), "c": np.zeros(width)}
    elif kind == "patch":
        S = {"K": rng.normal(0, np.sqrt(2 / (k * k)), (width, k, k)), "c": np.zeros(width)}
    else:
        raise ValueError(f"unknown stem {stem!r}")
    P = []
    for _ in range(blocks):
        C, layers = width, []
        for spec in block:
            d, C = _layer_init(spec, C, width, rng)
            layers.append(d)
        if C != width:
            raise ValueError("a residual block must end at width channels")
        P.append(layers)
    return {"stem": tuple(stem), "block": tuple(tuple(s) for s in block), "blocks": int(blocks), "width": int(width),
            "S": S, "P": P, "w": rng.uniform(-1, 1, width) * np.sqrt(6 / (width + 1)), "b": np.zeros(1)}


def _stem_fwd(net, X):
    kind, k = net["stem"]
    if kind == "conv":
        Z, Wn = _conv(X[..., None], net["S"]["K"], net["S"]["c"])
        return Z, (Wn, X.shape + (1,))
    Pt = _patches(X, k)
    return Pt @ net["S"]["K"].reshape(len(net["S"]["K"]), -1).T + net["S"]["c"], Pt


def _layer_fwd(spec, d, h):
    kind = spec[0]
    if kind == "conv":
        Z, Wn = _conv(h, d["K"], d["c"])
        return Z, (Wn, h.shape)
    if kind == "dw":
        p = spec[1] // 2
        Xp = np.pad(h, ((0, 0), (p, p), (p, p), (0, 0)))
        return _dw(Xp, d["K"], d["c"], h.shape[1], h.shape[2]), Xp
    if kind == "pw":
        return h @ d["W"] + d["c"], h
    if kind == "relu":
        return np.maximum(h, 0), h
    if kind == "gelu":
        return gelu(h), h
    return _ln(h, d["g"], d["b"])


def cnx_forward(net, X) -> dict:
    """Each patch through the stem, every residual block and the head: the last maps and the chance of a lesion.

    🗣️ Plain: the stem turns the patch into a small stack of maps. Each block reads those maps with its layers in
    order and adds what it found to what came in, so a block that finds nothing hands the maps on unchanged. The head
    averages each map over the patch and weighs the averages into one chance.
    💻 Developer: h = stem(X) (n, H', W', width); per block: u = h; for each layer: u = layer(u); h = h + u.
    g = h.mean over positions (n, width); z = g·w + b; p = σ(z). Returns {'cache', 'h', 'g', 'z', 'p'}.
    O(n · cnx_cost(net)['madds']).
    🔬 Technical: f(x) = σ(wᵀ GAP(h_B) + b), h_0 = stem(x), h_l = h_{l−1} + B_l(h_{l−1}), B_l the composition of the
    block's layers. ConvNeXt's block is dw7 → LN → pw(4C) → GELU → pw(C) (Liu et al. 2022, Figure 4), its head GAP →
    LN → linear; here the head has no LN.

    Hand-derived: width 1, stem ('conv', 1) with K = 1, c = 0; block ('dw', 3) · ('relu',) with the centre-1 stencil
    and c = −0.5; w = 1, b = −1; on [[0, 1], [1, 1]]: the block adds [[0, 0.5], [0.5, 0.5]], h = [[0, 1.5], [1.5,
    1.5]], g = 1.125, z = 0.125, p = 0.531209.
    """
    X = np.asarray(X, float)
    h, sc = _stem_fwd(net, X)
    caches = []
    for layers in net["P"]:
        u, bc = h, []
        for spec, d in zip(net["block"], layers):
            u, c_ = _layer_fwd(spec, d, u)
            bc.append(c_)
        caches.append(bc)
        h = h + u
    g = h.mean((1, 2))
    z = g @ net["w"] + net["b"][0]
    return {"cache": (sc, caches), "h": h, "g": g, "z": z, "p": _sigmoid(z)}


def cnx_predict_proba(net, X, batch: int = 500, logit: bool = False) -> np.ndarray:
    """The network's chance of a lesion for each patch, or its logit (the score before the sigmoid).

    🗣️ Plain: run each patch through the trained network and read the head. The logit puts the patches in the
    same order as the chance and never ties two confident patches at exactly 1.
    💻 Developer: cnx_forward(net, X)['p'] (or ['z']) in chunks of `batch` patches, shape (n,). Memory: one chunk.
    🔬 Technical: z = log(p/(1 − p)) is strictly increasing in p, so AUC and sensitivity at a given specificity are
    the same on either, except where p rounds to 0 or 1.

    Hand-derived: the network of cnx_forward gives [[0, 1], [1, 1]] the chance 0.531209 (logit 0.125).
    """
    X = np.asarray(X, float)
    key = "z" if logit else "p"
    return np.concatenate([cnx_forward(net, X[i:i + batch])[key] for i in range(0, len(X), batch)])


def _layer_back(spec, d, c_, dZ):
    kind, s = spec[0], (0, 1, 2)
    if kind == "conv":
        Wn, shape = c_
        dX, dK, dc = _conv_back(dZ, Wn, d["K"], shape)
        return dX, {"K": dK, "c": dc}
    if kind == "dw":
        Xp, k = c_, spec[1]
        p, (n, H, W, C) = k // 2, dZ.shape
        dK, dXp = np.zeros_like(d["K"]), np.zeros_like(Xp)
        for a in range(k):
            for b in range(k):
                dK[:, a, b] = np.einsum("nhwc,nhwc->c", dZ, Xp[:, a:a + H, b:b + W, :])
                dXp[:, a:a + H, b:b + W, :] += dZ * d["K"][:, a, b]
        return dXp[:, p:p + H, p:p + W, :], {"K": dK, "c": dZ.sum(s)}
    if kind == "pw":
        return dZ @ d["W"].T, {"W": np.tensordot(c_, dZ, axes=(s, s)), "c": dZ.sum(s)}
    if kind == "relu":
        return dZ * (c_ > 0), {}
    if kind == "gelu":
        return dZ * _gelu_slope(c_), {}
    xh, inv = c_
    dxh = dZ * d["g"]
    dX = inv * (dxh - dxh.mean(-1, keepdims=True) - xh * (dxh * xh).mean(-1, keepdims=True))
    return dX, {"g": (dZ * xh).sum(s), "b": dZ.sum(s)}


def cnx_loss_grad(net, X, y) -> dict:
    """The log loss on a batch and its slope for every weight, passed back through the head, the blocks and the stem.

    🗣️ Plain: score the chances against the answers, then pass the blame back layer by layer. At each block the
    blame splits: one share goes back through the block's layers, and an untouched copy goes straight back along the
    skip to the block's input.
    💻 Developer: δz = (p − y)/n; dw = gᵀδz, db = Σδz; δh = δz·w/positions; per block, last to first: δu = δh, each
    layer's backward in reverse order, δh ← δh + δu; the stem last. Returns {'loss', 'p', 'grads'}, grads shaped as
    the net: {'S': {...}, 'P': [[{...}, …], …], 'w', 'b'}. About twice the forward cost.
    🔬 Technical: L = −(1/n) Σ [y log p + (1 − y) log(1 − p)]. LN's slope: δx = (δx̂ − mean δx̂ − x̂·mean(δx̂·x̂))/σ,
    δx̂ = g·δy; GELU's slope Φ(x) + x·φ(x); a depthwise stencil's slope is the sum over positions of δout times the
    shifted input, channel by channel. Not convex.

    Hand-derived: the network of cnx_forward with y = 1: loss −log 0.531209 = 0.632599, δz = −0.468791,
    dw = 1.125·δz = −0.527389, db = −0.468791; every slope matches a numerical one.
    """
    y = np.asarray(y, float)
    f = cnx_forward(net, X)
    p, n = f["p"], len(y)
    q = np.clip(p, 1e-12, 1 - 1e-12)
    loss = -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    dz = (p - y) / n
    grads = {"w": f["g"].T @ dz, "b": np.array([dz.sum()]), "P": [None] * len(net["P"])}
    H, W = f["h"].shape[1:3]
    dh = np.broadcast_to((dz[:, None] * net["w"])[:, None, None, :] / (H * W), f["h"].shape).copy()
    sc, caches = f["cache"]
    for j in range(len(net["P"]) - 1, -1, -1):
        du, gs = dh, [None] * len(net["block"])
        for i in range(len(net["block"]) - 1, -1, -1):
            du, gs[i] = _layer_back(net["block"][i], net["P"][j][i], caches[j][i], du)
        grads["P"][j] = gs
        dh = dh + du
    kind, k = net["stem"]
    if kind == "conv":
        Wn, shape = sc
        _, dK, dc = _conv_back(dh, Wn, net["S"]["K"], shape)
    else:
        dK = np.tensordot(dh, sc, axes=([0, 1, 2], [0, 1, 2])).reshape(net["S"]["K"].shape)
        dc = dh.sum((0, 1, 2))
    grads["S"] = {"K": dK, "c": dc}
    return {"loss": loss, "p": p, "grads": grads}


def _flat(d) -> list:
    """Every weight array of a net (or its grads), in one fixed order."""
    out = [d["S"]["K"], d["S"]["c"]]
    for layers in d["P"]:
        for L in layers:
            out += [L[key] for key in sorted(L)]
    return out + [d["w"], d["b"]]


def cnx_fit(X, y, stem=("conv", 3), block=RESNET_BLOCK, blocks: int = 2, width: int = 8, epochs: int = 20,
            batch: int = 32, lr: float = 0.01, X_val=None, y_val=None, train_loss: bool = True, seed: int = SEED) -> dict:
    """Train a network by mini-batches with Adam, keeping the epoch with the smallest loss on held-back patches.

    🗣️ Plain: show the network a handful of labelled patches at a time and nudge every weight to shrink its
    mistakes; one pass through all the patches is an epoch. When patches are held back, the epoch kept is the one with
    the smallest mistakes on them.
    💻 Developer: net = cnx_init(stem, block, blocks, width, seed). Each epoch: a permutation (default_rng(seed)); per
    batch: cnx_loss_grad, adam_step(lr). After each epoch the log loss on all training patches (train_loss=False:
    only at the start and the end, NaN between, to save a forward pass a patch an epoch) and, if given, on X_val.
    Returns {'net' (lowest held-back loss, or the last), 'last', 'loss' (epochs + 1,), 'val' or None, 'best'}.
    O(epochs·n·cnx_cost(net)['madds']).
    🔬 Technical: Adam (Kingma and Ba 2015) at a constant rate, no weight decay, no augmentation; no convergence
    guarantee for this non-convex loss. Liu et al. (2022) trained with AdamW for 300 epochs with heavy augmentation;
    here one short recipe serves every rung of the ladder.

    Hand-derived: epochs = 0 returns the starting network ('loss' of length 1, 'best' 0). On 40 patches that are a
    bright centre pixel (lesion) or not, a one-block ConvNeXt-style network puts every patch on its side of ½ within
    40 epochs. train_loss=False gives the same network and end loss, with NaN in between.
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    net = cnx_init(stem, block, blocks, width, seed=seed)
    params, state = _flat(net), {}

    def lossof(A, b):
        q = np.clip(cnx_predict_proba(net, A), 1e-12, 1 - 1e-12)
        return -np.mean(b * np.log(q) + (1 - b) * np.log(1 - q))
    hist = [lossof(X, y)]
    val = [lossof(X_val, y_val)] if X_val is not None else None
    best, best_net = 0, copy.deepcopy(net)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(X))
        for i in range(0, len(X), batch):
            idx = order[i:i + batch]
            adam_step(params, _flat(cnx_loss_grad(net, X[idx], y[idx])["grads"]), state, lr)
        hist.append(lossof(X, y) if train_loss or epoch == epochs else np.nan)
        if val is not None:
            val.append(lossof(X_val, y_val))
            if val[-1] < val[best]:
                best, best_net = epoch, copy.deepcopy(net)
    if val is None:
        best, best_net = epochs, copy.deepcopy(net)
    return {"net": best_net, "last": net, "loss": np.array(hist), "val": None if val is None else np.array(val),
            "best": best}


def cnx_cost(net, size: int = 16) -> dict:
    """How many weights a network has, and how many multiply-adds with weights it spends on one size × size patch.

    🗣️ Plain: count the numbers the network learns, and count the multiplications it does per patch, layer by
    layer. Cutting the patch into 2 × 2 tiles at the start leaves a quarter of the positions, so every later layer
    does a quarter of the work; a depthwise stencil costs a channel's worth instead of every channel's.
    💻 Developer: per layer on H × W positions: conv H·W·C·C·k², dw H·W·C·k², pw H·W·C_in·C_out; stem conv H·W·C·k²,
    patchify (H/p)·(W/p)·C·p²; head C. Norms, activations and the skip's additions are not counted. Returns
    {'weights', 'madds', 'layers': [(name, madds), …]}. O(layers).
    🔬 Technical: a count of the code as run, not a timing: the k² shifted additions of a depthwise layer and the
    unrolled windows of a convolution cost memory traffic that a multiply-add count leaves out (Liu et al. 2022 report
    FLOPs and measured throughput side by side for this reason).

    Hand-derived: the 1,017-weight ConvNeXt-style net of cnx_init on 16 × 16: stem 2,048, dw 25,088, pw 16,384 and
    16,384, head 8: 59,912. The 341-weight ResNet-style net: stem 9,216, two convolutions 36,864 each, head 4: 82,948.
    """
    kind, k = net["stem"]
    H = size // k if kind == "patch" else size
    C = net["width"]
    rows = [("stem", H * H * C * k * k)]
    for _ in range(net["blocks"]):
        Cin = C
        for spec in net["block"]:
            if spec[0] == "conv":
                rows.append((f"conv{spec[1]}", H * H * Cin * Cin * spec[1] ** 2))
            elif spec[0] == "dw":
                rows.append((f"dw{spec[1]}", H * H * Cin * spec[1] ** 2))
            elif spec[0] == "pw":
                F = int(spec[1] * C)
                rows.append((f"pw{Cin}->{F}", H * H * Cin * F))
                Cin = F
    rows.append(("head", C))
    return {"weights": int(sum(a.size for a in _flat(net))), "madds": int(sum(m for _, m in rows)), "layers": rows}
