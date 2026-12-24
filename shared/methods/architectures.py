"""shared.methods.architectures — the ideas that carried convolutional networks from LeNet to ResNet, from scratch in
NumPy (module 16, Classic Architectures, 16.02.01): how far into the patch each unit sees (the receptive field), deep
stacks of 3 × 3 convolutions that keep the patch's size, the identity skip that makes a stack residual (He et al.
2016), and starting a network from another network's weights (transfer, as Esteva et al. 2017 started from ImageNet).

Conventions. X is patches × rows × columns (one channel), y is 0/1. A stack is a dict: 'K' and 'c', one filter bank
(filters, channels, k, k) and one bias vector per convolution, the first the stem (1 → width), then two per block
(width → width); 'w' (width,) and 'b' (1,), the output neuron; 'skip', whether each block adds its input back.
Every convolution is 'same': zeros pad the border so the maps keep the patch's size. The stack is pre-activation
(He et al. 2016, "Identity mappings"): the stem is linear, a block is h ← h + W₂ ⋆ ReLU(W₁ ⋆ ReLU(h)) with the skip or
h ← W₂ ⋆ ReLU(W₁ ⋆ ReLU(h)) without it, and the head is σ(w · mean over positions of ReLU(h) + b). Without the skip it
is a plain chain of convolutions with a ReLU between each pair, so the two differ by the "+ h" alone. No batch norm.

Cost: one convolution on n patches of H × W, C → F channels, k × k is O(n·H·W·F·C·k²) time and O(n·H·W·C·k²) memory
for the unrolled windows; a stack of L convolutions is L times that; backward about twice the forward."""
from __future__ import annotations

import copy

import numpy as np

from .autoencoders import adam_step

__all__ = ["receptive_field", "conv_same", "stack_init", "stack_forward", "stack_predict_proba", "stack_loss_grad",
           "stack_fit"]

SEED = 42


def _sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def receptive_field(layers) -> list[tuple[int, int]]:
    """How many input pixels across each layer's unit sees, and how far apart neighbouring units sit, layer by layer.

    🗣️ Plain: a unit in the first layer looks at a small square of the patch, say 3 × 3 pixels. A unit in the next
    layer looks at 3 × 3 of those, and each of them saw 3 × 3 pixels shifted by one, so together it sees 5 × 5. Every
    3 × 3 layer adds 2 pixels to the square; pooling makes later layers add more, because each of its units stands for a
    block of positions. That square is the unit's *receptive field*: nothing outside it can change the unit.
    💻 Developer: layers = [(k, s), …], a stencil (or pooling window) side k and its stride s. r₀ = 1, j₀ = 1;
    r_l = r_{l−1} + (k_l − 1)·j_{l−1}, j_l = j_{l−1}·s_l. Returns [(r_l, j_l), …]. O(layers).
    🔬 Technical: the receptive field of a unit is the support of its dependence on the input; for a chain of
    convolutions and poolings it is the side r_L above (Dumoulin and Visin 2016; Araujo et al. 2019). It bounds what a
    unit can use; how much weight a trained unit puts near the edge of that square (the effective receptive field) is
    another matter (Luo et al. 2016).

    Hand-derived: three 3 × 3 convolutions, stride 1: 3, 5, 7 (VGG's point: the field of one 7 × 7 stencil). A 3 × 3
    convolution, 2 × 2 pooling, then a 3 × 3 convolution: 3, 4, 8, with jumps 1, 2, 2. One 11 × 11 stencil with
    stride 4: (11, 4).
    """
    r, j, out = 1, 1, []
    for k, s in layers:
        r, j = r + (int(k) - 1) * j, j * int(s)
        out.append((r, j))
    return out


def _windows(Xp, k, H, W) -> np.ndarray:
    """(n, H + k − 1, W + k − 1, C) → (n, H, W, C·k·k): every k × k window, unrolled (channels last)."""
    V = np.lib.stride_tricks.sliding_window_view(Xp, (k, k), axis=(1, 2))         # (n, H, W, C, k, k)
    return V.reshape(V.shape[0], H, W, -1)


def _conv(X, K, c):
    """Same-padded cross-correlation, channels last: X (n, H, W, C), K (F, C, k, k) → (n, H, W, F), and the windows."""
    n, H, W, C = X.shape
    F, _, k, _ = K.shape
    p = k // 2
    P = _windows(np.pad(X, ((0, 0), (p, p), (p, p), (0, 0))), k, H, W)
    return P @ K.reshape(F, -1).T + c, P


def _conv_back(dZ, P, K, shape):
    """Slopes of a same-padded convolution: for its input (n, H, W, C), its filters and its biases."""
    n, H, W, C = shape
    F, _, k, _ = K.shape
    p = k // 2
    dK = np.tensordot(dZ, P, axes=([0, 1, 2], [0, 1, 2])).reshape(K.shape)
    dP = (dZ @ K.reshape(F, -1)).reshape(n, H, W, C, k, k)
    dXp = np.zeros((n, H + 2 * p, W + 2 * p, C))
    for a in range(k):
        for b in range(k):
            dXp[:, a:a + H, b:b + W, :] += dP[..., a, b]
    return dXp[:, p:p + H, p:p + W, :], dK, dZ.sum((0, 1, 2))


def conv_same(X, K, c=None) -> np.ndarray:
    """Slide each stencil over each patch with a border of zeros, so the map has the patch's own size.

    🗣️ Plain: the same stencil sliding as in a first CNN, but the patch is first framed with a one-pixel border of
    zeros (for a 3 × 3 stencil), so the stencil can sit on every pixel, edges included. The map comes out the same
    size as the patch, which is what lets one stack layer after layer without the patch shrinking away.
    💻 Developer: X (n, H, W) or (n, C, H, W); K (F, k, k) or (F, C, k, k), k odd; c (F,) or None. Pads k // 2 zeros,
    unrolls the windows, one matrix product. Returns (n, F, H, W). O(n·H·W·F·C·k²).
    🔬 Technical: cross-correlation with zero padding p = (k − 1)/2; equal to convolution.conv2d(X, K, c, pad=p).
    Equivariant to shifts away from the border; at the border the zeros act as dark pixels.

    Hand-derived: the 3 × 3 box (every weight 1/9) on a 3 × 3 patch of ones gives corners 4/9, edges 6/9, centre 1.
    """
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 3 else X
    K = np.asarray(K, float)
    K = K[:, None] if K.ndim == 3 else K
    if K.shape[1] != X.shape[1] or K.shape[-1] % 2 == 0:
        raise ValueError("filters need the patches' channels and an odd side")
    Z, _ = _conv(X.transpose(0, 2, 3, 1), K, 0.0 if c is None else np.asarray(c, float))
    return Z.transpose(0, 3, 1, 2)


def stack_init(blocks: int = 1, width: int = 4, skip: bool = True, k: int = 3, seed: int = SEED) -> dict:
    """A fresh stack: a stem convolution, then `blocks` blocks of two convolutions each, with or without the skip.

    🗣️ Plain: every stencil starts as random numbers, drawn so that a signal passing through one layer keeps about
    the same size. A plain stack and a residual stack made with the same seed have exactly the same starting numbers;
    the only difference is whether each block adds what came in to what it passes on.
    💻 Developer: K drawn N(0, 2/fan-in), fan-in = channels·k² (He et al. 2015), c = 0; w uniform on
    ±√(6/(width + 1)), b = 0. Convolutions: 1 + 2·blocks; weights 9·width + 2·blocks·9·width² + biases + width + 1
    for k = 3. default_rng(seed). O(weights).
    🔬 Technical: He initialisation keeps E‖h‖² constant through a ReLU layer in expectation; with few channels the
    spread around that expectation is large. With the skip, each block adds its branch's variance to the identity's,
    so ‖h‖ grows with depth; no batch norm or rescaling is applied.

    Hand-derived: blocks 1, width 4: convolutions 3; weights 4·9 + 2·4·4·9 = 324, biases 12, output 5: 341 in all.
    blocks 8: 17 convolutions. Same seed, skip True or False: identical K.
    """
    rng = np.random.default_rng(seed)
    K = [rng.normal(0, np.sqrt(2 / (k * k)), (width, 1, k, k))]
    for _ in range(2 * blocks):
        K.append(rng.normal(0, np.sqrt(2 / (width * k * k)), (width, width, k, k)))
    return {"K": K, "c": [np.zeros(width) for _ in K], "w": rng.uniform(-1, 1, width) * np.sqrt(6 / (width + 1)),
            "b": np.zeros(1), "skip": bool(skip)}


def stack_forward(net, X) -> dict:
    """Every layer's maps for each patch, the averaged last maps and the chance of a lesion.

    🗣️ Plain: the stem lays its stencils over the patch. Each block then keeps only the positive parts (ReLU), lays
    its first stencils, keeps the positive parts again and lays its second. A residual block adds the block's input to
    that answer, so whatever came in still goes on even if the block's stencils add nothing; a plain block passes on
    only its own answer, so a block that answers zero everywhere wipes the patch out for every layer after it.
    💻 Developer: h = conv(X, K₀) + c₀; per block: a = max(h, 0), u = max(conv(a, K₁) + c₁, 0), v = conv(u, K₂) + c₂,
    h = h + v (skip) or v. maps = max(h, 0) (n, width, H, W); g = mean of maps over positions; z = g·w + b; p = σ(z).
    Returns {'cache', 'maps', 'g', 'z', 'p'}. O(n·H·W·Σ F·C·k²).
    🔬 Technical: f(x) = σ(wᵀ GAP(ReLU(h_B)) + b), h_l = h_{l−1} + F_l(h_{l−1}) or F_l(h_{l−1}), F_l = W₂ ⋆ ReLU ∘
    (W₁ ⋆ ReLU(·) + c₁) + c₂. With the skip, ∂h_B/∂h_l = I + Σ (products of branch Jacobians), so the input's slope is
    never only a product of B branch Jacobians (He et al. 2016).

    Hand-derived: width 1, stem and K₁ the identity stencil (centre 1), c₁ = −0.5, K₂ centre 2, w = 1, b = −1, on
    [[0, 1], [1, 1]]: u = [[0, 0.5], [0.5, 0.5]], v = [[0, 1], [1, 1]]; with the skip h = [[0, 2], [2, 2]], g = 1.5,
    z = 0.5, p = 0.622459; plain h = v, g = 0.75, z = −0.25, p = 0.437823. With K₂ = 0 the plain stack gives g = 0.
    """
    h = np.asarray(X, float)[..., None]
    Z, P = _conv(h, net["K"][0], net["c"][0])
    cache = [(P, None, h.shape)]
    h = Z
    for j in range(1, len(net["K"]), 2):
        a = np.maximum(h, 0)
        Z1, P1 = _conv(a, net["K"][j], net["c"][j])
        u = np.maximum(Z1, 0)
        Z2, P2 = _conv(u, net["K"][j + 1], net["c"][j + 1])
        cache += [(P1, h, a.shape), (P2, Z1, u.shape)]
        h = Z2 + h if net["skip"] else Z2
    maps = np.maximum(h, 0)
    g = maps.mean((1, 2))
    z = g @ net["w"] + net["b"][0]
    return {"cache": cache, "h": h, "maps": maps.transpose(0, 3, 1, 2), "g": g, "z": z, "p": _sigmoid(z)}


def stack_predict_proba(net, X, batch: int = 2000, logit: bool = False) -> np.ndarray:
    """The stack's chance of a lesion for each patch, or its logit (the score before the sigmoid).

    🗣️ Plain: run each patch through the trained stack and read the output neuron. The logit puts the patches in the
    same order as the chance and never ties two confident patches at exactly 1.
    💻 Developer: stack_forward(net, X)['p'] (or ['z']) in chunks of `batch` patches, shape (n,). Memory: one chunk.
    🔬 Technical: z = log(p/(1 − p)) is strictly increasing in p, so AUC and sensitivity at a given specificity are
    the same on either, except where p rounds to 0 or 1.

    Hand-derived: the residual stack of stack_forward gives [[0, 1], [1, 1]] the chance 0.622459 (logit 0.5).
    """
    X = np.asarray(X, float)
    key = "z" if logit else "p"
    return np.concatenate([stack_forward(net, X[i:i + batch])[key] for i in range(0, len(X), batch)])


def stack_loss_grad(net, X, y) -> dict:
    """The log loss on a batch and its slope for every weight, passed back through the blocks and their skips.

    🗣️ Plain: score the chances against the answers, then pass the blame back layer by layer. At a residual block
    the blame splits: one share goes back through the block's stencils, and an untouched copy goes straight back along
    the skip to the block's input. A plain block has only the first route, so if its stencils pass nothing back, the
    layers before it get no blame and cannot learn.
    💻 Developer: δz = (p − y)/n; dw = gᵀδz, db = Σδz; δh = δz·w/positions·[h_B > 0]; per block, last to first:
    δu, dK₂, dc₂ = conv_back(δh); δa, dK₁, dc₁ = conv_back(δu·[Z₁ > 0]); δh ← δa·[h > 0] + δh (skip) or δa·[h > 0];
    the stem last. Returns {'loss', 'p', 'grads': {'K': […], 'c': […], 'w', 'b'}}. About twice the forward cost.
    🔬 Technical: L = −(1/n) Σ [y log p + (1 − y) log(1 − p)]. The skip adds the identity to each block's Jacobian, so
    ∂L/∂h_l = ∂L/∂h_B (I + …) keeps a term that does not pass through any branch. Not convex; ReLU's slope at 0 is 0.

    Hand-derived: the residual stack of stack_forward with y = 1: loss −log 0.622459 = 0.474077, δz = −0.377541,
    dw = 1.5·δz = −0.566312, db = −0.377541.
    """
    y = np.asarray(y, float)
    f = stack_forward(net, X)
    p, n = f["p"], len(y)
    q = np.clip(p, 1e-12, 1 - 1e-12)
    loss = -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    dz = (p - y) / n
    grads = {"w": f["g"].T @ dz, "b": np.array([dz.sum()]), "K": [None] * len(net["K"]), "c": [None] * len(net["K"])}
    H, W = f["h"].shape[1:3]
    dh = (dz[:, None] * net["w"])[:, None, None, :] / (H * W) * (f["h"] > 0)
    for j in range(len(net["K"]) - 2, 0, -2):
        P1, h_in, s1 = f["cache"][j]
        P2, Z1, s2 = f["cache"][j + 1]
        du, grads["K"][j + 1], grads["c"][j + 1] = _conv_back(dh, P2, net["K"][j + 1], s2)
        da, grads["K"][j], grads["c"][j] = _conv_back(du * (Z1 > 0), P1, net["K"][j], s1)
        dh = da * (h_in > 0) + (dh if net["skip"] else 0)
    P0, _, s0 = f["cache"][0]
    _, grads["K"][0], grads["c"][0] = _conv_back(dh, P0, net["K"][0], s0)
    return {"loss": loss, "p": p, "grads": grads}


def stack_fit(X, y, blocks: int = 1, width: int = 4, skip: bool = True, epochs: int = 20, batch: int = 32,
              lr: float = 0.01, X_val=None, y_val=None, start=None, seed: int = SEED) -> dict:
    """Train a stack by mini-batches with Adam, from random weights or from another stack's stencils (transfer).

    🗣️ Plain: show the stack a handful of labelled patches at a time and nudge every weight to shrink its mistakes;
    one pass through all the patches is an *epoch*. Started from scratch, every stencil begins random. Started by
    *transfer*, the stencils are copied from a stack trained on a different question, and only the output neuron
    starts afresh; then every weight is trained on the new patches, as Esteva's network was. When patches are held
    back, the epoch kept is the one with the smallest mistakes on them.
    💻 Developer: net = stack_init(blocks, width, skip, seed); if start: K, c copied from start (same shape), w, b
    stay new. Each epoch: a permutation (default_rng(seed)); per batch: stack_loss_grad, adam_step(lr). After each
    epoch the log loss on all training patches and, if given, on X_val. Returns {'net' (lowest held-back loss, or the
    last), 'last', 'loss' (epochs + 1,), 'val' or None, 'best'}. O(epochs·n·cost of one patch).
    🔬 Technical: Adam (Kingma and Ba 2015) at a constant rate; no convergence guarantee for this non-convex loss.
    Transfer here is fine-tuning of every layer from a source network with its classifier replaced (Esteva et al.
    2017, Methods); the same seed gives the same batch order and output neuron with or without a start, so the two
    arms are paired.

    Hand-derived: epochs = 0 returns the starting network ('loss' of length 1, 'best' 0); with a start its K equal the
    start's and its w is stack_init's. On 40 patches that are a bright centre pixel (lesion) or not, a 3-convolution
    stack puts every patch on its side of ½ within 40 epochs.
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    net = stack_init(blocks, width, skip, seed=seed)
    if start is not None:
        net["K"] = [a.copy() for a in start["K"]]
        net["c"] = [a.copy() for a in start["c"]]
    params, state = net["K"] + net["c"] + [net["w"], net["b"]], {}

    def lossof(A, b):
        q = np.clip(stack_predict_proba(net, A), 1e-12, 1 - 1e-12)
        return -np.mean(b * np.log(q) + (1 - b) * np.log(1 - q))
    hist = [lossof(X, y)]
    val = [lossof(X_val, y_val)] if X_val is not None else None
    best, best_net = 0, copy.deepcopy(net)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(X))
        for i in range(0, len(X), batch):
            idx = order[i:i + batch]
            g = stack_loss_grad(net, X[idx], y[idx])["grads"]
            adam_step(params, g["K"] + g["c"] + [g["w"], g["b"]], state, lr)
        hist.append(lossof(X, y))
        if val is not None:
            val.append(lossof(X_val, y_val))
            if val[-1] < val[best]:
                best, best_net = epoch, copy.deepcopy(net)
    if val is None:
        best, best_net = epochs, copy.deepcopy(net)
    return {"net": best_net, "last": net, "loss": np.array(hist), "val": None if val is None else np.array(val),
            "best": best}
