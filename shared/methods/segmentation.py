"""shared.methods.segmentation — labelling every pixel of a patch as lesion or not, from scratch in NumPy (module 16,
Beyond Classification, 16.03.01): the U-Net (Ronneberger, Fischer and Brox 2015), an encoder that halves the patch
with pooling and a decoder that doubles it back with up-convolutions, joined at every level by skips that hand the
encoder's full-resolution maps across; pixel losses for a lesion that covers few of the pixels (log loss, log loss
with the lesion's pixels weighted up, soft Dice); and the overlap measures that score a drawn outline (Dice, the band
of pixels either side of the true edge).

Conventions. X is patches × rows × columns (one channel); M has the same shape, 1 where the pixel is lesion. Rows and
columns must divide by 2^depth. A net is a dict: 'enc', depth + 1 levels (the last the bottleneck), each
[K₁, c₁, K₂, c₂], two 3 × 3 filter banks (F, C, 3, 3) and their biases; 'up', depth up-convolutions [U, c],
U (C, 2, 2, F); 'dec', depth levels [K₁, c₁, K₂, c₂], the first bank taking 2F channels, the up-convolution's F
then the skip's F; 'w' (widths[0],) and 'b' (1,), a 1 × 1 output convolution; 'skips'. Every 3 × 3 convolution is
'same' (a border of zeros) and followed by ReLU; pooling is 2 × 2 max; the up-convolution is linear. Without skips
the skip's channels are zeros: the two nets have the same weights and shapes and differ by what the skip carries.
Index l = 0 is the finest level (the patch's own size).

Cost: a 3 × 3 convolution on n patches of H × W, C → F channels is O(n·H·W·F·C·9); each level down has a quarter of
the positions and, with widths doubling, four times F·C, so the encoder's levels cost about the same, each decoder
level about twice that (the skip doubles its input), and a net is O(n·H·W·w₀²·depth); backward is about twice the
forward. Memory O(n·H·W·w₀·9) for the unrolled windows. Widths (4, 8, 16): 395,264 multiply-adds per 16 × 16 patch."""
from __future__ import annotations

import copy

import numpy as np

from .architectures import _conv, _conv_back
from .autoencoders import adam_step

__all__ = ["dice", "boundary_band", "pixel_loss", "unet_init", "unet_forward", "unet_predict_proba", "unet_loss_grad",
           "unet_fit"]

SEED = 42


def _sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def dice(M, P) -> np.ndarray:
    """How much a drawn outline and the true one overlap, patch by patch: 1 is the same pixels, 0 none in common.

    🗣️ Plain: count the pixels both outlines call lesion, double it, and divide by the pixels each calls lesion,
    added together. Drawing too much and drawing too little both lower it. A patch with no lesion where nothing is
    drawn has nothing to score (left blank); a patch with no lesion where something is drawn scores 0.
    💻 Developer: M, P (n, H, W) or (H, W), read as true where nonzero. 2·|M ∧ P| / (|M| + |P|) per patch; NaN where
    both are empty. Returns (n,) (a float for one patch). O(n·H·W). For one Dice over many patches pooled, pass
    M.reshape(1, -1), P.reshape(1, -1).
    🔬 Technical: Dice (1945) = Sørensen coefficient = F1 score of the pixel labels = 2·IoU/(1 + IoU). It ignores the
    true negatives, so a lesion of a few pixels and one of many count alike; one pixel's error moves a small lesion's
    Dice by about 1/|M| and a large one's by less.

    Hand-derived: truth 4 pixels, drawing 6, 3 in common: 2·3/(4 + 6) = 0.6. Truth empty, drawing empty: NaN; truth
    empty, drawing 1 pixel: 0.
    """
    M, P = np.asarray(M) != 0, np.asarray(P) != 0
    one = M.ndim == 2
    M, P = M.reshape(len(M) if not one else 1, -1), P.reshape(len(P) if not one else 1, -1)
    both, size = (M & P).sum(1), M.sum(1) + P.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.where(size > 0, 2 * both / np.maximum(size, 1), np.nan)
    return float(d[0]) if one else d


def boundary_band(M) -> np.ndarray:
    """The pixels on either side of each lesion's edge: lesion pixels with a clear neighbour, clear pixels with a
    lesion neighbour.

    🗣️ Plain: walk round the outline of the lesion. The pixels just inside the line and just outside it are the
    band; every other pixel is either deep inside the lesion or well away from it. An outline can be wrong in the
    band by being one pixel too tight or too loose; a mistake outside the band is a mistake about where the lesion is.
    💻 Developer: M (n, H, W) or (H, W). Neighbours are the four sharing a side; beyond the patch counts as clear.
    band = (M ∧ ¬erode(M)) ∨ (¬M ∧ dilate(M)). Returns a boolean array of M's shape. O(n·H·W).
    🔬 Technical: the inner and outer 4-connected contours, the morphological gradient of M with the cross structuring
    element. An outline whose errors all lie in the band is within one pixel of the truth everywhere (its Hausdorff
    distance under the city-block metric is at most 1).

    Hand-derived: a 3 × 3 square of lesion at the centre of a 5 × 5 patch: inner band the 8 edge pixels of the square,
    outer band the 12 pixels that share a side with it (the corners of the 5 × 5 do not), 20 in all; the centre is not
    in the band.
    """
    M = np.asarray(M) != 0
    one = M.ndim == 2
    A = M[None] if one else M
    P = np.pad(A, ((0, 0), (1, 1), (1, 1)))
    nb = [P[:, 1:-1, :-2], P[:, 1:-1, 2:], P[:, :-2, 1:-1], P[:, 2:, 1:-1]]
    eroded = A & nb[0] & nb[1] & nb[2] & nb[3]
    dilated = A | nb[0] | nb[1] | nb[2] | nb[3]
    band = (A & ~eroded) | (~A & dilated)
    return band[0] if one else band


def pixel_loss(z, M, loss: str = "bce", pos_weight: float = 1.0, eps: float = 1.0) -> tuple[float, np.ndarray]:
    """The fine for a batch of pixel scores against the true lesion pixels, and its slope for every score.

    🗣️ Plain: the network gives every pixel a chance of being lesion. The *log loss* fines each pixel by how
    confidently it was wrong and averages the fines; when 1 pixel in 25 is lesion, saying "almost certainly clear"
    everywhere already keeps the average fine low. *Weighting* multiplies the fine on lesion pixels by a factor, often
    the ratio of clear to lesion pixels, so the few lesion pixels count as much as the many clear ones. *Soft Dice*
    fines the overlap itself, one minus the Dice of the chances, so drawing nothing scores the worst possible fine
    however few the lesion pixels are.
    💻 Developer: z, M same shape (any). p = σ(z), N = z.size. 'bce': L = (1/N)·Σ wᵢ·[−yᵢ log pᵢ − (1 − yᵢ) log(1 − pᵢ)],
    wᵢ = pos_weight where yᵢ = 1, else 1; ∂L/∂zᵢ = wᵢ(pᵢ − yᵢ)/N. 'dice': I = Σ p y, S = Σ p + Σ y,
    L = 1 − (2I + eps)/(S + eps); ∂L/∂zᵢ = −[2yᵢ(S + eps) − (2I + eps)]/(S + eps)²·pᵢ(1 − pᵢ). One Dice over the whole
    batch (V-Net, Milletari et al. 2016, squared the terms of S). Returns (L, ∂L/∂z). O(N).
    🔬 Technical: with constant p, the weighted log loss is minimised at p = wπ/(wπ + 1 − π) for lesion share π, so
    w = (1 − π)/π puts that minimum at ½: weighting moves the chance a network is trained towards, and with it where
    a fixed line of ½ falls (Ronneberger et al. 2015 add a border term for touching objects, not used here). Soft Dice
    is not a mean over pixels: each pixel's slope depends on the whole batch, and it is not a proper scoring rule, so
    its chances need not be calibrated.

    Hand-derived: z = 0 on two pixels, one lesion: 'bce' L = log 2 = 0.693147, slopes (−0.25, 0.25); pos_weight 3:
    L = 2·log 2 = 1.386294, slopes (−0.75, 0.25). 'dice', eps 1: I = 0.5, S = 2, L = 1 − 2/3 = 0.333333; slopes
    −(2·3 − 2)/9·0.25 = −0.111111 for the lesion pixel and 2/9·0.25 = 0.055556 for the other.
    """
    z = np.asarray(z, float)
    y = (np.asarray(M) != 0).astype(float)
    p, N = _sigmoid(z), z.size
    if loss == "bce":
        wgt = np.where(y > 0, float(pos_weight), 1.0)
        L = np.sum(wgt * (y * np.logaddexp(0, -z) + (1 - y) * np.logaddexp(0, z))) / N
        return float(L), wgt * (p - y) / N
    if loss == "dice":
        inter, S = np.sum(p * y), np.sum(p) + np.sum(y)
        L = 1 - (2 * inter + eps) / (S + eps)
        dD = (2 * y * (S + eps) - (2 * inter + eps)) / (S + eps) ** 2
        return float(L), -dD * p * (1 - p)
    raise ValueError("loss is 'bce' or 'dice'")


def unet_init(widths=(4, 8, 16), skips: bool = True, seed: int = SEED) -> dict:
    """A fresh U-Net: two convolutions at each level down, an up-convolution and two convolutions at each level up.

    🗣️ Plain: the *encoder* reads the patch at full size, then halves it (keeping the largest value of each 2 × 2
    block, *pooling*) and reads again with more stencils, down to a small coarse map, the *bottleneck*: a summary of
    what is where, roughly. The *decoder* climbs back, doubling the map's size at each step (an *up-convolution*:
    every value is spread over a 2 × 2 block). A *skip* hands the encoder's map at each size straight across to the
    decoder at the same size, so the fine detail the pooling threw away is back on the table. Every number starts
    random; a net with skips and one without, made with the same seed, start with exactly the same numbers.
    💻 Developer: depth = len(widths) − 1. enc[l]: K (w_l, w_{l−1}, 3, 3), K (w_l, w_l, 3, 3), w_{−1} = 1; up[l]:
    U (w_{l+1}, 2, 2, w_l); dec[l]: K (w_l, 2w_l, 3, 3), K (w_l, w_l, 3, 3); out w (w₀,). Convolutions
    N(0, 2/fan-in), fan-in = channels·9; U N(0, 2/w_{l+1}); w uniform ±√(6/(w₀ + 1)); every bias 0.
    default_rng(seed). O(weights).
    🔬 Technical: He initialisation (He et al. 2015) for the ReLU convolutions; the up-convolution is a transposed
    convolution with a 2 × 2 kernel and stride 2, so each output pixel has fan-in w_{l+1}. The weights on the skip's
    channels of dec[l]'s first bank are drawn in both nets; without skips they meet zeros, so their slope is zero
    and training leaves them where they started.

    Hand-derived: widths (4, 8, 16): enc 188 + 880 + 3,488, up 520 + 132, dec 1,744 + 440, output 5: 7,397 weights
    and biases. Same seed, skips True or False: every array equal.
    """
    rng = np.random.default_rng(seed)
    widths = [int(w) for w in widths]
    depth = len(widths) - 1

    def bank(F, C):
        return rng.normal(0, np.sqrt(2 / (C * 9)), (F, C, 3, 3))
    enc, prev = [], 1
    for w in widths:
        enc.append([bank(w, prev), np.zeros(w), bank(w, w), np.zeros(w)])
        prev = w
    up = [[rng.normal(0, np.sqrt(2 / widths[l + 1]), (widths[l + 1], 2, 2, widths[l])), np.zeros(widths[l])]
          for l in range(depth)]
    dec = [[bank(widths[l], 2 * widths[l]), np.zeros(widths[l]), bank(widths[l], widths[l]), np.zeros(widths[l])]
           for l in range(depth)]
    w0 = widths[0]
    return {"enc": enc, "up": up, "dec": dec, "w": rng.uniform(-1, 1, w0) * np.sqrt(6 / (w0 + 1)), "b": np.zeros(1),
            "skips": bool(skips)}


def _flat(d) -> list:
    return [a for lv in d["enc"] for a in lv] + [a for lv in d["up"] for a in lv] + [a for lv in d["dec"] for a in lv] + [d["w"], d["b"]]


def _pool2(A):
    n, H, W, C = A.shape
    B = A.reshape(n, H // 2, 2, W // 2, 2, C).transpose(0, 1, 3, 5, 2, 4).reshape(n, H // 2, W // 2, C, 4)
    idx = B.argmax(-1)
    return np.take_along_axis(B, idx[..., None], -1)[..., 0], idx


def _pool2_back(dP, idx, shape):
    n, H, W, C = shape
    D = np.zeros((n, H // 2, W // 2, C, 4))
    np.put_along_axis(D, idx[..., None], dP[..., None], -1)
    return D.reshape(n, H // 2, W // 2, C, 2, 2).transpose(0, 1, 4, 2, 5, 3).reshape(n, H, W, C)


def _up(X, U, c):
    n, h, w, C = X.shape
    F = U.shape[-1]
    T = (X.reshape(-1, C) @ U.reshape(C, 4 * F)).reshape(n, h, w, 2, 2, F)
    return T.transpose(0, 1, 3, 2, 4, 5).reshape(n, 2 * h, 2 * w, F) + c


def _up_back(dY, X, U):
    n, h, w, C = X.shape
    F = U.shape[-1]
    D = dY.reshape(n, h, 2, w, 2, F).transpose(0, 1, 3, 2, 4, 5).reshape(-1, 4 * F)
    return (D @ U.reshape(C, 4 * F).T).reshape(n, h, w, C), (X.reshape(-1, C).T @ D).reshape(U.shape), dY.sum((0, 1, 2))


def _pair(h, lv):
    """Two same-padded 3 × 3 convolutions with ReLU after each: output, and what backward needs."""
    Z1, P1 = _conv(h, lv[0], lv[1])
    a = np.maximum(Z1, 0)
    Z2, P2 = _conv(a, lv[2], lv[3])
    return np.maximum(Z2, 0), (P1, Z1, h.shape, P2, Z2, a.shape)


def _pair_back(dh, lv, c):
    P1, Z1, s1, P2, Z2, s2 = c
    da, dK2, dc2 = _conv_back(dh * (Z2 > 0), P2, lv[2], s2)
    dx, dK1, dc1 = _conv_back(da * (Z1 > 0), P1, lv[0], s1)
    return dx, [dK1, dc1, dK2, dc2]


def unet_forward(net, X) -> dict:
    """Every pixel's score and chance of being lesion, with what the backward pass needs.

    🗣️ Plain: down: read the patch with two stencil layers, keep that map for the skip, halve it, read again, and so
    on to the bottleneck. Up: spread the coarse map over twice the size, lay the skip's map from the same size beside
    it, read the pair with two stencil layers, and climb again. Last, one weighted sum of the final maps at each pixel
    gives that pixel's score, and the sigmoid turns it into a chance.
    💻 Developer: h = X[..., None]; for l ≤ depth: (pool if l > 0) → two conv-ReLU → s_l (kept). For l = depth − 1 … 0:
    u = up(h), h = two conv-ReLU of concat(u, s_l or zeros). z = h·w + b (n, H, W); p = σ(z). Channels last inside.
    Returns {'z', 'p', 'cache'}. O(n·H·W·w₀²·depth).
    🔬 Technical: f(x) = σ(w ⊤ D₀(U₀(D₁(… E_L(P(E_{L−1}(…)))…)) ⊕ E₀(x)) + b) pixelwise, ⊕ channel concatenation, Eₗ, Dₗ
    two same-padded 3 × 3 convolutions with ReLU, P 2 × 2 max-pooling, Uₗ a stride-2 transposed convolution
    (Ronneberger et al. 2015, with zero padding so the output keeps the input's size, as their valid convolutions and
    cropping do not).

    Hand-derived: widths (1, 1), every 3 × 3 bank the identity stencil (centre 1), biases 0, U = 1, w = 1, b = 0, on
    the 2 × 2 patch [[0, 1], [2, 3]]: the encoder keeps it, pools it to [[3]], the up-convolution spreads 3 over the
    2 × 2, the decoder's first bank adds the two channels; with skips z = [[3, 4], [5, 6]], without z = 3 everywhere.
    """
    h = np.asarray(X, float)[..., None]
    skips, enc_c, pools = [], [], []
    for l, lv in enumerate(net["enc"]):
        if l > 0:
            pools.append(h.shape)
            h, idx = _pool2(h)
            pools[-1] = (idx, pools[-1])
        h, c = _pair(h, lv)
        enc_c.append(c)
        skips.append(h)
    dec_c = {}
    for l in reversed(range(len(net["up"]))):
        U, cu = net["up"][l]
        u = _up(h, U, cu)
        s = skips[l] if net["skips"] else np.zeros_like(skips[l])
        h_in = h
        h, c = _pair(np.concatenate([u, s], -1), net["dec"][l])
        dec_c[l] = (h_in, u.shape[-1], c)
    z = h @ net["w"] + net["b"][0]
    return {"z": z, "p": _sigmoid(z), "cache": {"enc": enc_c, "pool": pools, "dec": dec_c, "h": h}}


def unet_predict_proba(net, X, batch: int = 500, logit: bool = False) -> np.ndarray:
    """Each pixel's chance of being lesion (or its logit), for every patch.

    🗣️ Plain: run every patch through the trained net and read the chance it gives each pixel. Drawing the outline
    is then a matter of choosing a line: pixels whose chance is above it are lesion.
    💻 Developer: unet_forward(net, X)['p'] (or ['z']) in chunks of `batch` patches; shape (n, H, W). Memory: one chunk.
    🔬 Technical: z = log(p/(1 − p)) is strictly increasing in p, so any line on p is a line on z; on z two confident
    pixels never tie at exactly 1.

    Hand-derived: the identity net of unet_forward gives [[0, 1], [2, 3]] the logits [[3, 4], [5, 6]] and the chances
    σ(3) = 0.952574 … σ(6) = 0.997527.
    """
    X = np.asarray(X, float)
    key = "z" if logit else "p"
    return np.concatenate([unet_forward(net, X[i:i + batch])[key] for i in range(0, len(X), batch)])


def unet_loss_grad(net, X, M, loss: str = "bce", pos_weight: float = 1.0) -> dict:
    """The pixel loss on a batch and its slope for every weight, passed back down the decoder, across the skips and up
    the encoder.

    🗣️ Plain: score every pixel's chance against the true outline, then pass the blame back. At each level of the
    decoder the blame splits: one share goes down the up-convolution to the coarser maps, the other back along the
    skip to the encoder's map at the same size, so the encoder's first layers hear directly about the edges they got
    wrong. Without skips, every share of blame has to come back through the bottleneck.
    💻 Developer: L, δz = pixel_loss(z, M, loss, pos_weight); dw = Σ h·δz, db = Σ δz, δh = δz·w. Per decoder level,
    finest first: back through the two convolutions; split the concat's slope into the up part (back through U to the
    coarser level) and the skip part (added to that encoder level's output). Then the encoder, bottleneck first, with
    pooling's slope routed to the position that held the maximum. Returns {'loss', 'p', 'grads'} with grads shaped
    like the net. About twice the forward cost.
    🔬 Technical: reverse-mode differentiation of unet_forward; ∂L/∂s_l = ∂L/∂(skip channels of dec[l]) + ∂L/∂s_l
    through P and the levels below. ReLU's slope at 0 is taken as 0; max-pooling's slope goes to the first maximum.

    Hand-derived: the identity net of unet_forward, with every pixel of [[0, 1], [2, 3]] lesion and 'bce': L = mean
    of log(1 + e^{−z}) for z = 3, 4, 5, 6 = 0.018982; db = −mean(1 − σ(z)) = −0.018644.
    """
    f = unet_forward(net, X)
    L, dz = pixel_loss(f["z"], M, loss, pos_weight)
    cache, h = f["cache"], f["cache"]["h"]
    grads = {"enc": [None] * len(net["enc"]), "up": [None] * len(net["up"]), "dec": [None] * len(net["dec"]),
             "w": np.tensordot(h, dz, ([0, 1, 2], [0, 1, 2])), "b": np.array([dz.sum()])}
    dh = dz[..., None] * net["w"]
    dskip = [None] * len(net["up"])
    for l in range(len(net["up"])):
        h_in, F, c = cache["dec"][l]
        dcat, grads["dec"][l] = _pair_back(dh, net["dec"][l], c)
        dskip[l] = dcat[..., F:] if net["skips"] else 0.0
        dh, dU, dcu = _up_back(dcat[..., :F], h_in, net["up"][l][0])
        grads["up"][l] = [dU, dcu]
    for l in reversed(range(len(net["enc"]))):
        dx, grads["enc"][l] = _pair_back(dh, net["enc"][l], cache["enc"][l])
        if l > 0:
            idx, shape = cache["pool"][l - 1]
            dh = _pool2_back(dx, idx, shape) + dskip[l - 1]
    return {"loss": L, "p": f["p"], "grads": grads}


def unet_fit(X, M, widths=(4, 8, 16), skips: bool = True, loss: str = "bce", pos_weight: float = 1.0, epochs: int = 20,
             batch: int = 16, lr: float = 0.01, X_val=None, M_val=None, seed: int = SEED) -> dict:
    """Train a U-Net by mini-batches with Adam on the patches and their true outlines.

    🗣️ Plain: show the net a handful of outlined patches at a time and nudge every number to shrink the pixel fine;
    one pass through all the patches is an *epoch*. When patches are held back, the epoch kept is the one whose fine
    on them was smallest, so the net is not kept past the point where it stopped improving on patches it never saw.
    💻 Developer: net = unet_init(widths, skips, seed); each epoch a permutation (default_rng(seed)); per batch
    unet_loss_grad, adam_step(lr). After each epoch the loss on all training patches and, if given, on X_val.
    Returns {'net' (lowest held-back loss, or the last), 'last', 'loss' (epochs + 1,), 'val' or None, 'best'}.
    O(epochs·n·cost of one patch).
    🔬 Technical: Adam (Kingma and Ba 2015) at a constant rate; no convergence guarantee on this non-convex loss. The
    same seed gives the same starting weights and batch order with skips or without, and for every loss, so arms
    trained on the same patches are paired. No augmentation (Ronneberger et al. relied on elastic deformation).

    Hand-derived: epochs = 0 returns the starting net ('loss' of length 1, 'best' 0). On 24 patches of 4 × 4 whose
    lesion pixels lie in 0.7–1 and clear pixels in 0–0.3, widths (2, 4), lr 0.02 and batches of 8 label every pixel
    correctly within 40 epochs.
    """
    X, M = np.asarray(X, float), (np.asarray(M) != 0).astype(float)
    rng = np.random.default_rng(seed)
    net = unet_init(widths, skips, seed=seed)
    params, state = _flat(net), {}

    def lossof(A, B):
        return pixel_loss(unet_predict_proba(net, A, logit=True), B, loss, pos_weight)[0]
    hist = [lossof(X, M)]
    val = [lossof(np.asarray(X_val, float), np.asarray(M_val) != 0)] if X_val is not None else None
    best, best_net = 0, copy.deepcopy(net)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(X))
        for i in range(0, len(X), batch):
            idx = order[i:i + batch]
            adam_step(params, _flat(unet_loss_grad(net, X[idx], M[idx], loss, pos_weight)["grads"]), state, lr)
        hist.append(lossof(X, M))
        if val is not None:
            val.append(lossof(np.asarray(X_val, float), np.asarray(M_val) != 0))
            if val[-1] < val[best]:
                best, best_net = epoch, copy.deepcopy(net)
    if val is None:
        best, best_net = epochs, copy.deepcopy(net)
    return {"net": best_net, "last": net, "loss": np.array(hist), "val": None if val is None else np.array(val),
            "best": best}
