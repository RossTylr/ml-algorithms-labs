"""shared.methods.convolution — convolution, pooling and a first convolutional network from scratch in NumPy (module 16,
Convolutional Neural Networks, 16.01.01): a small stencil of weights slid over an image patch, max-pooling, a network of
convolution blocks closed by global average pooling and one output neuron, its training by mini-batches with or without
flips and turns of the patches, and the class activation map that says where in the patch the score came from (Zhou et
al. 2016, as used by CheXNet, Rajpurkar et al. 2017).

Conventions. X is patches × rows × columns (one channel), y is 0/1. A network is a dict: 'K' and 'c', lists with one
filter bank (filters, channels, h, w) and one bias vector per convolution block; 'pool', the block's pooling size (1 =
none); 'w' (filters of the last block,) and 'b' (1,), the output neuron; 'train', which blocks' filters training may
move. Every block is convolution (valid, stride 1, no flip of the stencil, as in every deep-learning library) → ReLU →
max-pool. The output is σ(w · mean over positions of the last block + b). A block whose stencil covers the whole patch
is a dense layer, so the same code also trains a network with no weight sharing.

Cost: one block on n patches of H × W with F filters of C × h × w is O(n·H·W·F·C·h·w) time and O(n·H·W·C·h·w) memory
for the unrolled windows; backward is about twice the forward."""
from __future__ import annotations

import numpy as np

from .autoencoders import adam_step

__all__ = ["conv2d", "max_pool", "dihedral", "cnn_init", "cnn_forward", "cnn_predict_proba", "cnn_loss_grad", "cnn_fit",
           "class_activation_map"]

SEED = 42


def _sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def _nchw(X) -> np.ndarray:
    X = np.asarray(X, float)
    return X[:, None] if X.ndim == 3 else X


def _windows(X, h, w) -> np.ndarray:
    """(n, C, H, W) → (n, H', W', C·h·w): every h × w window, unrolled."""
    V = np.lib.stride_tricks.sliding_window_view(X, (h, w), axis=(2, 3))         # (n, C, H', W', h, w)
    n, C, Hp, Wp = V.shape[:4]
    return V.transpose(0, 2, 3, 1, 4, 5).reshape(n, Hp, Wp, C * h * w)


def conv2d(X, K, c=None, pad: int = 0) -> np.ndarray:
    """Slide each filter over each patch and write down, at every position, the weighted sum of the pixels under it.

    🗣️ Plain: a filter is a small square of numbers, a stencil. Lay it on the top-left corner of the patch, multiply each
    pixel by the number above it and add up: that total is one pixel of the answer. Move one pixel along and repeat,
    until the stencil has visited every position. Where the patch looks like the stencil the total is large, so the
    answer is a map of where the stencil's pattern is.
    💻 Developer: X (n, H, W) or (n, C, H, W); K (F, h, w) or (F, C, h, w); c (F,) or None; pad zeros on every side.
    out[i, f, r, s] = Σ_{ch, a, b} X[i, ch, r + a, s + b]·K[f, ch, a, b] + c[f]. Unrolls the windows
    (sliding_window_view) and does one matrix product. Returns (n, F, H + 2·pad − h + 1, W + 2·pad − w + 1). O(n·H·W·F·C·h·w).
    🔬 Technical: this is cross-correlation, (X ⋆ K)(r, s) = Σ X(r + a, s + b) K(a, b); convolution proper flips K, and
    deep-learning libraries call cross-correlation convolution because a learnt K absorbs the flip. It is linear in X
    and equivariant to shifts: moving the patch by one pixel moves the map by one pixel, away from the borders.

    Hand-derived: X = [[1, 2, 3], [4, 5, 6], [7, 8, 9]], K = [[1, 0], [0, −1]]: each output is X(r, s) − X(r + 1, s + 1),
    so [[−4, −4], [−4, −4]]. A step from dark to bright, rows [0, 0, 0, 1] three times, with the Sobel filter
    [[−1, 0, 1], [−2, 0, 2], [−1, 0, 1]] gives [[0, 4]]: nothing before the edge, (1 + 2 + 1)·1 = 4 across it.
    """
    X = _nchw(X)
    K = np.asarray(K, float)
    K = K[:, None] if K.ndim == 3 else K
    if K.shape[1] != X.shape[1]:
        raise ValueError(f"filters have {K.shape[1]} channels, patches {X.shape[1]}")
    if pad:
        X = np.pad(X, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    F, _, h, w = K.shape
    out = _windows(X, h, w) @ K.reshape(F, -1).T
    if c is not None:
        out = out + np.asarray(c, float)
    return out.transpose(0, 3, 1, 2)


def _pool(A, s):
    """Max-pool with the mask of where each maximum came from (ties share the slope equally)."""
    if s == 1:
        return A, None
    n, F, H, W = A.shape
    H2, W2 = H // s, W // s
    R = A[:, :, :H2 * s, :W2 * s].reshape(n, F, H2, s, W2, s)
    out = R.max((3, 5))
    mask = R == out[:, :, :, None, :, None]
    return out, mask / mask.sum((3, 5), keepdims=True)


def max_pool(A, size: int = 2) -> np.ndarray:
    """Cut each map into size × size blocks and keep only the largest value in each.

    🗣️ Plain: after the stencil has made its map, look at each 2 × 2 block of the map and keep its strongest answer.
    The map is a quarter of the size, and a pattern that moves by one pixel inside a block still gives the same answer:
    the map now says "somewhere around here", not "exactly here".
    💻 Developer: A (n, F, H, W) → (n, F, H // size, W // size); rows and columns past a whole block are dropped.
    A reshape to (n, F, H/s, s, W/s, s) and a max over the two block axes. O(n·F·H·W).
    🔬 Technical: max over non-overlapping windows; invariant to shifts that stay inside a window, not to others. Its
    slope is 1 at each block's maximum and 0 elsewhere (shared equally between tied maxima here).

    Hand-derived: [[1, 2, 0, 0], [3, 4, 0, 5], [0, 0, 1, 1], [6, 0, 1, 1]] → [[4, 5], [6, 1]].
    """
    return _pool(_nchw(A) if np.ndim(A) == 3 else np.asarray(A, float), size)[0]


def dihedral(X, k) -> np.ndarray:
    """Turn and flip patches: k = 0–3 turns a patch k quarter-turns anticlockwise, k = 4–7 mirrors it left–right first.

    🗣️ Plain: the eight ways to lay a square photo on a table face up or face down, turned any number of quarter
    turns. A lesion is still a lesion in all eight; the network is shown a different one of them each time it sees the
    patch, so that it cannot learn which way up the patch was.
    💻 Developer: X (n, H, W) with H = W; k an int or (n,) ints in 0–7. Returns the transformed copy. k ≥ 4: mirror
    columns (np.flip axis −1), then np.rot90 k mod 4 times. O(n·H·W).
    🔬 Technical: the dihedral group D₄ of the square. k ∈ {0, 4} is random horizontal flipping, CheXNet's only
    augmentation (Rajpurkar et al. 2017). Augmenting with a group only helps when the label is invariant under it.

    Hand-derived: [[1, 2], [3, 4]] with k = 1 → [[2, 4], [1, 3]]; with k = 4 → [[2, 1], [4, 3]]; k = 2 → [[4, 3], [2, 1]].
    """
    X = np.asarray(X)
    k = np.broadcast_to(np.asarray(k, int), (len(X),))
    out = X.copy()
    for j in range(8):
        i = k == j
        if i.any():
            Y = np.flip(X[i], -1) if j >= 4 else X[i]
            out[i] = np.rot90(Y, j % 4, axes=(-2, -1))
    return out


def cnn_init(blocks=((8, 3, 2),), size: int = 16, fixed=None, seed: int = SEED) -> dict:
    """A fresh network: random stencils in every convolution block, or hand-made ones held fixed in the first.

    🗣️ Plain: before any learning each filter is a stencil of random numbers. A hand-made stencil, an edge detector
    for instance, can be put in place of the first block's random ones and kept: then training only learns how much to
    trust each stencil's answer.
    💻 Developer: blocks = ((filters, stencil side, pool size), …). K uniform on ±√(6/fan-in) (He), c = 0, w uniform on
    ±√(6/(filters + 1)) (Glorot), b = 0. fixed (F, h, w) replaces block 1's filters and marks them untrainable (the
    biases still train). size checks that each block fits. default_rng(seed). O(weights).
    🔬 Technical: He et al. (2015) for ReLU blocks; a stencil of side = size is a dense layer of `filters` ReLU units.

    Hand-derived: blocks ((8, 3, 2),) has 8·9 + 8 filter weights and biases and 8 + 1 output weights: 89; maps 16 → 14
    → 7. blocks ((8, 16, 1),) has 8·256 + 8 + 9 = 2065 weights, a dense layer. All |K| ≤ √(6/9) = 0.816 for 3 × 3.
    """
    rng = np.random.default_rng(seed)
    net = {"K": [], "c": [], "pool": [], "train": []}
    C, side = 1, size
    for j, (F, h, s) in enumerate(blocks):
        if j == 0 and fixed is not None:
            K = np.asarray(fixed, float)
            K = K[:, None] if K.ndim == 3 else K
            F, h = K.shape[0], K.shape[-1]
        else:
            K = rng.uniform(-1, 1, (F, C, h, h)) * np.sqrt(6 / (C * h * h))
        side = (side - h + 1) // s
        if side < 1:
            raise ValueError(f"block {j} leaves no positions")
        net["K"].append(K); net["c"].append(np.zeros(F)); net["pool"].append(s)
        net["train"].append(not (j == 0 and fixed is not None))
        C = F
    net["w"] = rng.uniform(-1, 1, C) * np.sqrt(6 / (C + 1))
    net["b"] = np.zeros(1)
    return net


def cnn_forward(net, X) -> dict:
    """Every block's maps for each patch, the average of the last maps, and the chance of a lesion.

    🗣️ Plain: each block lays its stencils over the patch, keeps only positive answers (ReLU: a negative total becomes
    0) and pools. The last block's maps are each averaged to one number per stencil, and the output neuron weighs those
    numbers into a chance between 0 and 1.
    💻 Developer: H = X; per block: P = windows(H), Z = P @ K + c, A = max(Z, 0), H = pool(A). g = mean of H over
    positions, z = g·w + b, p = σ(z). Returns {'cache': per-block (P, Z, mask, input shape), 'maps' (last H), 'g', 'z', 'p'}.
    O(n·Σ H·W·F·C·h·w).
    🔬 Technical: f(x) = σ(wᵀ GAP(φ_L ∘ … ∘ φ_1(x)) + b), φ = pool ∘ ReLU ∘ (· ⋆ K + c). Without pooling, shifting the
    whole patch shifts every map, so the global average changes only through what enters or leaves at the borders;
    pooling of size s keeps that for shifts by multiples of s and regroups its blocks for others.

    Hand-derived: one 1 × 1 filter K = 1, c = −0.5, pool 1, w = 4, b = −1 on the patch [[0, 1], [1, 1]]: maps
    [[0, 0.5], [0.5, 0.5]], g = 0.375, z = 0.5, p = σ(0.5) = 0.622459.
    """
    H, cache = _nchw(X), []
    for K, c, s in zip(net["K"], net["c"], net["pool"]):
        F, _, h, w = K.shape
        P = _windows(H, h, w)
        Z = P @ K.reshape(F, -1).T + c                                           # (n, H', W', F)
        A = np.maximum(Z, 0).transpose(0, 3, 1, 2)
        Hn, mask = _pool(A, s)
        cache.append((P, Z, mask, H.shape, A.shape))
        H = Hn
    g = H.mean((2, 3))
    z = g @ net["w"] + net["b"][0]
    return {"cache": cache, "maps": H, "g": g, "z": z, "p": _sigmoid(z)}


def cnn_predict_proba(net, X, batch: int = 2000, logit: bool = False) -> np.ndarray:
    """The network's chance of a lesion for each patch, or its logit (the score before the sigmoid).

    🗣️ Plain: run each patch through the trained network and read the output neuron's answer. The logit is the same
    answer before it is squeezed between 0 and 1; it puts patches in the same order and never ties two confident
    patches at exactly 1.
    💻 Developer: cnn_forward(net, X)['p'] (or ['z'] if logit) in chunks of `batch` patches, shape (n,). O(as
    cnn_forward); memory that of one chunk.
    🔬 Technical: trained on the log loss, p estimates P(lesion | patch) only as far as the network is flexible enough
    and not overfitted; it is a ranking first and a probability second. z = log(p/(1 − p)) is strictly increasing in
    p, so AUC and sensitivity at a given specificity are the same on either, except where p rounds to 0 or 1.

    Hand-derived: the network of cnn_forward gives [[0, 1], [1, 1]] the chance 0.622459 (logit 0.5) and [[0, 0],
    [0, 0]] σ(−1) = 0.268941 (logit −1).
    """
    X = _nchw(X)
    key = "z" if logit else "p"
    return np.concatenate([cnn_forward(net, X[i:i + batch])[key] for i in range(0, len(X), batch)])


def cnn_loss_grad(net, X, y) -> dict:
    """The log loss on a batch of patches and its slope for every weight, by back-propagation through the blocks.

    🗣️ Plain: score the chances against the true answers, then pass the blame back: from the output neuron to each
    stencil's average, from the average to every position, through the pooling only to the position that won its
    block, through ReLU only where the total was positive, and from there to every weight of the stencil that made it.
    💻 Developer: δz = (p − y)/n; dw = gᵀδz, db = Σδz; δH = δz·w / positions; per block, last to first: δA = unpool(δH)
    (mask), δZ = δA·[Z > 0], dK = Σ_positions Pᵀ δZ, dc = Σ δZ, δP = δZ Kᵀ, folded back onto the input window by window.
    Returns {'loss', 'p', 'grads': {'K': [...], 'c': [...], 'w', 'b'}}. About twice the forward cost.
    🔬 Technical: L = −(1/n) Σ [y log p + (1 − y) log(1 − p)], CheXNet's loss with its weights w₊ = |N|/(|P| + |N|),
    w₋ = |P|/(|P| + |N|) set equal, as they are when lesions are half the patches. Not convex in the stencils; ReLU and
    max are differentiable almost everywhere and the slope at a kink is taken as 0 (ReLU) or shared (tied max).

    Hand-derived: the network of cnn_forward on [[0, 1], [1, 1]] with y = 1: loss −log 0.622459 = 0.474077, δz =
    −0.377541, dw = 0.375·δz = −0.141578, db = −0.377541, dc = 3·(1/4)·4·δz = −1.132623 (three positions positive),
    dK = (1/4)·4·δz·(1 + 1 + 1) = −1.132623.
    """
    y = np.asarray(y, float)
    f = cnn_forward(net, X)
    p, n = f["p"], len(y)
    q = np.clip(p, 1e-12, 1 - 1e-12)
    loss = -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    dz = (p - y) / n
    grads = {"w": f["g"].T @ dz, "b": np.array([dz.sum()]), "K": [None] * len(net["K"]), "c": [None] * len(net["K"])}
    Hs = f["maps"].shape
    dH = (dz[:, None] * net["w"])[:, :, None, None] * np.ones(Hs) / (Hs[2] * Hs[3])
    for j in reversed(range(len(net["K"]))):
        P, Z, mask, in_shape, a_shape = f["cache"][j]
        K, s = net["K"][j], net["pool"][j]
        F, C, h, w = K.shape
        if s == 1:
            dA = dH
        else:
            dA = np.zeros(a_shape)
            H2, W2 = dH.shape[2], dH.shape[3]
            dA[:, :, :H2 * s, :W2 * s] = (mask * dH[:, :, :, None, :, None]).reshape(a_shape[0], F, H2 * s, W2 * s)
        dZ = dA.transpose(0, 2, 3, 1) * (Z > 0)                                   # (n, H', W', F)
        grads["K"][j] = np.einsum("nijf,nijk->fk", dZ, P).reshape(K.shape)
        grads["c"][j] = dZ.sum((0, 1, 2))
        if j:
            dP = (dZ @ K.reshape(F, -1)).reshape(*dZ.shape[:3], C, h, w)
            dH = np.zeros(in_shape)
            Hp, Wp = dZ.shape[1], dZ.shape[2]
            for a in range(h):
                for b in range(w):
                    dH[:, :, a:a + Hp, b:b + Wp] += dP[..., a, b].transpose(0, 3, 1, 2)
    return {"loss": loss, "p": p, "grads": grads}


def _params(net):
    keep = [K for K, t in zip(net["K"], net["train"]) if t]
    return keep + list(net["c"]) + [net["w"], net["b"]]


def _copy(net):
    return {k: ([a.copy() for a in v] if k in ("K", "c") else (list(v) if isinstance(v, list) else v.copy()))
            for k, v in net.items()}


def cnn_fit(X, y, blocks=((8, 3, 2),), fixed=None, epochs: int = 30, batch: int = 32, lr: float = 0.01,
            augment: str | None = None, X_val=None, y_val=None, snapshots=(), seed: int = SEED) -> dict:
    """Train a network by mini-batches with Adam, optionally showing each patch turned or flipped at random.

    🗣️ Plain: show the network a handful of labelled patches at a time, move every weight a little to shrink its
    mistakes on them, and go through all the patches again and again (each pass is an *epoch*). With augmentation each
    patch is shown mirrored or turned at random each time, as if the clinic had more patches. When patches are held
    back for checking, the network kept is the one that made the smallest mistakes on them, as CheXNet's was.
    💻 Developer: net = cnn_init(blocks, H, fixed, seed); each epoch: a permutation (default_rng(seed)); per batch of
    `batch`: augment None, 'flip' (k ∈ {0, 4}) or 'dihedral' (k ∈ 0–7), drawn from default_rng(seed + 1), applied by
    dihedral(); g = cnn_loss_grad; adam_step(lr).
    After each epoch the log loss on the unaugmented training patches and, if given, on X_val. Returns {'net' (lowest
    validation loss, or the last), 'last', 'loss' (epochs + 1,), 'val' (epochs + 1,) or None, 'best' (epoch of 'net'),
    'snap' {e: (the network 'net' would have been had training stopped after epoch e, its epoch) for e in snapshots}}.
    O(epochs·n·cost of one patch).
    🔬 Technical: Adam (Kingma and Ba 2015) at a constant rate; CheXNet also decayed the rate on plateaus. Same seed →
    same first weights and same batch order with or without augmentation, so arms differing in one setting are paired.

    Hand-derived: epochs = 0 returns the starting network with 'loss' of length 1 and 'best' 0. Fixed filters come out
    of training unchanged. A snapshot at epoch e equals the 'net' of a run with epochs = e and the same seed. On 40
    patches that are a bright centre pixel (lesion) or not, one 1 × 1 filter learns to put every training patch on its
    side of ½ within 60 epochs.
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    rng, flips = np.random.default_rng(seed), np.random.default_rng(seed + 1)          # batch order; augmentation draws
    net = cnn_init(blocks, X.shape[-1], fixed, seed)
    params, state = _params(net), {}
    def lossof(A, b):
        q = np.clip(cnn_predict_proba(net, A), 1e-12, 1 - 1e-12)
        return -np.mean(b * np.log(q) + (1 - b) * np.log(1 - q))
    hist = [lossof(X, y)]
    val = [lossof(X_val, y_val)] if X_val is not None else None
    best, best_net, snap = 0, _copy(net), {}
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(X))
        for i in range(0, len(X), batch):
            idx = order[i:i + batch]
            Xb = X[idx]
            if augment:
                Xb = dihedral(Xb, flips.choice([0, 4] if augment == "flip" else np.arange(8), len(idx)))
            g = cnn_loss_grad(net, Xb, y[idx])["grads"]
            grads = [gK for gK, t in zip(g["K"], net["train"]) if t] + list(g["c"]) + [g["w"], g["b"]]
            adam_step(params, grads, state, lr)
        hist.append(lossof(X, y))
        if val is not None:
            val.append(lossof(X_val, y_val))
            if val[-1] < val[best]:
                best, best_net = epoch, _copy(net)
        if epoch in snapshots:
            snap[epoch] = (_copy(best_net), best) if val is not None else (_copy(net), epoch)
    if val is None:
        best, best_net = epochs, _copy(net)
    return {"net": best_net, "last": net, "loss": np.array(hist), "val": None if val is None else np.array(val),
            "best": best, "snap": snap}


def _centres(net, size):
    """Input-pixel coordinate of the centre of each cell of the last block's maps."""
    off, step, side = 0.0, 1.0, size
    for K, s in zip(net["K"], net["pool"]):
        h = K.shape[-1]
        off += (h - 1) / 2 * step
        side = side - h + 1
        off += (s - 1) / 2 * step
        step *= s
        side //= s
    return off + step * np.arange(side)


def class_activation_map(net, X) -> np.ndarray:
    """Where in each patch the lesion score came from: the last maps weighed by the output weights, enlarged to the patch.

    🗣️ Plain: the network's score is an average over positions of a weighted sum of its last maps. Keep that weighted
    sum before averaging and it is a map of how much each part of the patch pushed the score up or down. Stretched back
    to the patch's size and laid over it, it is CheXNet's heatmap. It always has a hottest point, lesion or not.
    💻 Developer: M = Σ_k w_k·maps_k (cnn_forward), then separable linear interpolation T M Tᵀ from the cells' centres
    (in input pixels, from each block's stencil and pool sizes) to every pixel, edges held flat. Returns (n, H, W). The
    mean of M before enlarging, plus b, is the logit z. O(cnn_forward + n·H·W).
    🔬 Technical: M_c = Σ_k w_{c,k} f_k (Zhou et al. 2016; Rajpurkar et al. 2017, section 6); z_c = mean(M_c) + b_c holds
    because global averaging is linear. M_c shows what the score used, not where the lesion is: the two agree only as
    far as the network learnt the lesion and not something that travels with it.

    Hand-derived: the network of cnn_forward (1 × 1 stencil, no pooling) gives [[0, 1], [1, 1]] the map 4·[[0, 0.5],
    [0.5, 0.5]] = [[0, 2], [2, 2]], whose mean 1.5 plus b = −1 is z = 0.5. A 1 × 1 stencil pooled 2 × 2 on a 4 × 4 patch
    has centres 0.5 and 2.5, so pixel 1 takes ¾ of cell 0 and ¼ of cell 1.
    """
    X = _nchw(X)
    size = X.shape[-1]
    M = np.einsum("nfij,f->nij", cnn_forward(net, X)["maps"], net["w"])
    ctr, px = _centres(net, size), np.arange(size, dtype=float)
    if len(ctr) == 1:
        return np.repeat(np.repeat(M, size, 1), size, 2)
    T = np.stack([np.interp(px, ctr, e) for e in np.eye(len(ctr))], 1)            # (size, cells): linear, edges flat
    return np.einsum("ri,nij,sj->nrs", T, M, T)
