"""shared.methods.attribution — where in the patch a trained network's answer came from (module 27, Explainability, 27.03.01):
the slope of a CNN's score for every pixel and for every block's maps, Grad-CAM (Selvaraju et al. 2017), integrated
gradients (Sundararajan et al. 2017), the attention a vision transformer's class token pays to each patch, in the last block
or rolled out over all blocks (Abnar and Zuidema 2020), and three ways to score a map against where the lesion truly is.

Conventions. CNNs are shared.methods.convolution dicts and transformers shared.methods.vision dicts. The CNN score
explained is the logit z, the score before the sigmoid. A map is (n, H, W) on the patch's own pixels; a mask is 0/1 of the
same shape (1 = lesion). Every slope is exact back-propagation through the network as run (ReLU's slope at 0 is 0, a tied
max-pool shares its slope), not a finite difference.

Cost: one backward pass costs about one forward pass of shared.methods.convolution; integrated gradients with m steps is
m + 2 of them. Attention maps reuse the transformer's own attention weights: O(n·T²) per block, O(n·T³) for roll-out."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from . import convolution as cv

__all__ = ["cnn_backprop", "grad_cam", "integrated_gradients", "attention_map", "upsample_tokens", "pixel_auc",
           "peak_in_mask", "top_pixels"]

SEED = 42


def cnn_backprop(net, X) -> dict:
    """The CNN's logit for each patch and its slope with respect to every pixel and to every block's output maps.

    🗣️ Plain: nudge one pixel of the patch up a hair and watch the network's lesion score: the slope is how far the score
    moves per unit of nudge. Doing this for every pixel at once, exactly, is what training already does for the weights;
    here the same blame is passed one step further, back to the pixels themselves.
    💻 Developer: X (n, H, W), already on the network's scale. One cnn_forward, then the chain rule from dz = 1: the output
    neuron spreads w_k / positions over block L's maps; per block, last to first: un-pool (max-pool mask), ReLU gate (Z > 0),
    fold the stencils back onto the input windows. Returns {'z', 'p', 'maps' [block j's pooled output (n, F, h, w)],
    'dmaps' [∂z/∂maps, same shapes], 'dX' (n, H, W)}. O(forward); memory that of cnn_forward's cache.
    🔬 Technical: ∂z/∂x for z = wᵀ GAP(φ_L ∘ … ∘ φ_1(x)) + b. The network is piecewise linear in x, so the slope is constant
    inside each region where no ReLU or pool switches, and z(x) = z(0) + ∂z/∂x·x is not true in general (biases).

    Hand-derived: one 1 × 1 stencil K = 1, c = −0.5, pool 1, w = 4, b = −1 on [[0, 1], [1, 1]] (cnn_forward's example):
    z = 0.5, maps [[0, 0.5], [0.5, 0.5]], ∂z/∂maps = 4/4 = 1 everywhere, ∂z/∂x = 1·K·[x − 0.5 > 0] = [[0, 1], [1, 1]].
    """
    f = cv.cnn_forward(net, X)
    maps = [cv._pool(np.maximum(Z, 0).transpose(0, 3, 1, 2), s)[0] for (_, Z, _, _, _), s in zip(f["cache"], net["pool"])]
    Hs = f["maps"].shape
    dH = np.broadcast_to(net["w"][None, :, None, None] / (Hs[2] * Hs[3]), Hs).copy()
    dmaps = [None] * len(net["K"])
    for j in reversed(range(len(net["K"]))):
        dmaps[j] = dH
        P, Z, mask, in_shape, a_shape = f["cache"][j]
        K, s = net["K"][j], net["pool"][j]
        F, C, h, w = K.shape
        if s == 1:
            dA = dH
        else:
            dA = np.zeros(a_shape)
            H2, W2 = dH.shape[2], dH.shape[3]
            dA[:, :, :H2 * s, :W2 * s] = (mask * dH[:, :, :, None, :, None]).reshape(a_shape[0], F, H2 * s, W2 * s)
        dZ = dA.transpose(0, 2, 3, 1) * (Z > 0)
        dP = (dZ @ K.reshape(F, -1)).reshape(*dZ.shape[:3], C, h, w)
        dH = np.zeros(in_shape)
        Hp, Wp = dZ.shape[1], dZ.shape[2]
        for a in range(h):
            for b in range(w):
                dH[:, :, a:a + Hp, b:b + Wp] += dP[..., a, b].transpose(0, 3, 1, 2)
    return {"z": f["z"], "p": f["p"], "maps": maps, "dmaps": dmaps, "dX": dH[:, 0]}


def _centres_to(net, size, j):
    """Input-pixel centre of each cell of block j's pooled maps."""
    off, step, side = 0.0, 1.0, size
    for K, s in list(zip(net["K"], net["pool"]))[:j + 1]:
        h = K.shape[-1]
        off += (h - 1) / 2 * step
        side = side - h + 1
        off += (s - 1) / 2 * step
        step *= s
        side //= s
    return off + step * np.arange(side)


def grad_cam(net, X, block: int = -1, relu: bool = True) -> np.ndarray:
    """Grad-CAM: one block's maps, each weighed by how much the score rises with it on average, enlarged to the patch.

    🗣️ Plain: each filter of a block makes a map of where its pattern is. Ask, for each filter, "if this map were a little
    brighter everywhere, how much would the lesion score rise?" Add the maps up with those answers as weights and keep only
    the positive part: what is left is a picture of where the patterns that pushed the score up sit. Where nothing pushed
    it up the picture is blank.
    💻 Developer: r = cnn_backprop(net, X); A, dA = r['maps'][block], r['dmaps'][block]; α = dA.mean over positions (n, F);
    M = Σ_k α_k A_k, ReLU if relu; separable linear interpolation from the cells' centres (in input pixels) to every pixel,
    edges held flat, as class_activation_map does. Returns (n, H, W). O(cnn_backprop + n·H·W).
    🔬 Technical: L = ReLU(Σ_k α_k A^k), α_k = (1/Z) Σ_ij ∂z/∂A^k_ij (Selvaraju et al. 2017, eq. 1–2). For the last block of a
    network closed by global average pooling, ∂z/∂A^k_ij = w_k/Z, so L = ReLU(CAM)/Z: Grad-CAM there is the class activation
    map with its negative part cut away. On earlier blocks the weights vary by patch.

    Hand-derived: cnn_backprop's network on [[0, 1], [1, 1]]: α = 4/4 = 1, map [[0, 0.5], [0.5, 0.5]] (1 × 1 stencil, no pool:
    cells sit on the pixels). With w = −4 instead, α = −1, Σ = [[0, −0.5], [−0.5, −0.5]] and the map is all 0; relu=False
    keeps −0.5. Last block: grad_cam(relu=False)·positions = class_activation_map.
    """
    X = np.asarray(X, float)
    r = cnn_backprop(net, X)
    j = block % len(net["K"])
    A, dA = r["maps"][j], r["dmaps"][j]
    M = np.einsum("nf,nfij->nij", dA.mean((2, 3)), A)
    if relu:
        M = np.maximum(M, 0)
    size, ctr = X.shape[-1], _centres_to(net, X.shape[-1], j)
    if len(ctr) == 1:
        return np.repeat(np.repeat(M, size, 1), size, 2)
    T = np.stack([np.interp(np.arange(size, dtype=float), ctr, e) for e in np.eye(len(ctr))], 1)
    return np.einsum("ri,nij,sj->nrs", T, M, T)


def integrated_gradients(grad_fn, X, baseline=0.0, steps: int = 64) -> dict:
    """Integrated gradients: walk from a reference patch to the real one and add up each pixel's slope along the way.

    🗣️ Plain: start from a patch with nothing in it (the reference), fade the real patch in a little at a time, and at
    each step note how much each pixel is pushing the score. A pixel's credit is its average push times how far it moved
    from the reference. The credits add up to the score of the real patch minus the score of the reference, so nothing
    is lost or invented; but the answer depends on what was chosen as "nothing".
    💻 Developer: grad_fn(X) → (z (n,), ∂z/∂X (n, …)). Midpoint rule: α_m = (m + ½)/steps, m = 0 … steps − 1;
    attr = (X − X′)·mean_m grad_fn(X′ + α_m(X − X′)). Returns {'attr', 'z', 'z0' (score of X′), 'gap' (Σ attr − (z − z0))}.
    O(steps + 2 backward passes); memory one batch.
    🔬 Technical: IG_i(x) = (x_i − x′_i) ∫₀¹ ∂f/∂x_i(x′ + α(x − x′)) dα (Sundararajan et al. 2017). Completeness
    Σ_i IG_i = f(x) − f(x′) holds exactly for the integral of a function differentiable almost everywhere along the path;
    the midpoint sum's gap shrinks as steps grow, slowly where the path crosses ReLU kinks. The baseline x′ is a choice,
    not part of the model.

    Hand-derived: cnn_backprop's network on [[0, 1], [1, 1]], baseline 0. The bright pixels' ReLU opens at α = 0.5. Steps 4:
    midpoints 0.125, 0.375, 0.625, 0.875, open at 2 of 4, so attr = [[0, 0.5], [0.5, 0.5]], Σ 1.5 = z − z0 = 0.5 − (−1),
    gap 0. Steps 3: midpoints 1/6, 1/2, 5/6; at ½ the total is exactly 0 and the slope is taken as 0, so attr = 1/3 each,
    gap 1 − 1.5 = −0.5.
    """
    X = np.asarray(X, float)
    B = np.broadcast_to(np.asarray(baseline, float), X.shape)
    total = np.zeros_like(X)
    for m in range(steps):
        total += grad_fn(B + (m + 0.5) / steps * (X - B))[1]
    attr = (X - B) * total / steps
    z, z0 = grad_fn(X)[0], grad_fn(np.array(B))[0]
    return {"attr": attr, "z": z, "z0": z0, "gap": attr.reshape(len(X), -1).sum(1) - (z - z0)}


def attention_map(alpha, grid, extra: int = 1, rollout: bool = False, residual: float = 0.5) -> np.ndarray:
    """How much attention the reading token pays to each patch, in the last block or rolled out through every block.

    🗣️ Plain: a transformer reads a scan as a row of small square pieces. In each block every piece hands out its attention,
    shares that add up to 1, to the pieces it reads. The answer is read off one extra token; its shares in the last block
    say which pieces it was reading at the end. Shares always add up to 1, so some piece always gets the most, lesion or
    not. Rolling out follows the shares back through every block, counting that each piece also keeps part of itself.
    💻 Developer: alpha = vit_forward(net, X)['alpha'] (global attention: per block (n, heads, T′, T′)). Average the heads.
    Last block: the query row of the reading token (row 0 when extra = 1; the mean of the first `extra` rows; the mean of all
    rows when extra = 0, as the average read). Roll-out: R = Π_b normalise(residual·I + (1 − residual)·A_b), later blocks
    on the left, then the same row. Columns of the extra tokens dropped; reshaped to grid. Returns (n, rows, cols).
    O(n·T′²) per block, O(n·T′³) to roll out.
    🔬 Technical: attention weights a_ij = softmax_j(q_i·k_j/√d) say where information was copied from, not how much it
    changed the answer; values, the feed-forward layers and the residual path can undo them. Roll-out (Abnar and Zuidema 2020)
    treats the residual connection as attention to oneself with weight ½ and multiplies through the blocks.

    Hand-derived: one block, one head, T′ = 3 (one extra token): row 0 = [0.5, 0.2, 0.3] → map [0.2, 0.3]. Roll-out over
    A1 = [[0.5, 0.25, 0.25], [0, 1, 0], [0, 0, 1]] then A2 = [[0, 1, 0], [0, 1, 0], [0, 0, 1]], residual ½: row 0 of
    A2′A1′ = 0.5·[0.75, 0.125, 0.125] + 0.5·[0, 1, 0] = [0.375, 0.5625, 0.0625] → map [0.5625, 0.0625].
    """
    A = [np.asarray(a, float).mean(1) for a in alpha]
    if rollout:
        R = np.eye(A[0].shape[-1])[None]
        for a in A:
            a = residual * np.eye(a.shape[-1]) + (1 - residual) * a
            R = (a / a.sum(-1, keepdims=True)) @ R
    else:
        R = A[-1]
    row = R[:, :extra].mean(1) if extra else R.mean(1)
    return row[:, extra:].reshape(len(row), *grid)


def upsample_tokens(M, patch: int) -> np.ndarray:
    """Spread each patch token's value over the pixels it covers.

    🗣️ Plain: each piece of the scan was one token; paint its value on every pixel of that piece.
    💻 Developer: M (n, rows, cols) → (n, rows·patch, cols·patch), np.repeat on both axes. O(n·pixels).
    🔬 Technical: nearest-neighbour enlargement; a token's value is constant over its patch, so pixels within one patch tie.

    Hand-derived: [[1, 2]] with patch 2 → [[1, 1, 2, 2], [1, 1, 2, 2]].
    """
    M = np.asarray(M)
    return np.repeat(np.repeat(M, patch, -2), patch, -1)


def pixel_auc(maps, masks) -> np.ndarray:
    """For each patch, the chance that a lesion pixel is hotter on the map than a pixel outside it (ties count half).

    🗣️ Plain: pick one pixel inside the lesion and one outside, from the same patch. If the map is hotter on the lesion pixel
    it scores 1, equal ½, cooler 0. Average over every such pair: 1 means the map ranks every lesion pixel above every other
    pixel, ½ means it does no better than a coin.
    💻 Developer: maps, masks (n, H, W). Midranks of each patch's map values (scipy rankdata, axis 1); AUC = (Σ ranks of
    lesion pixels − n₁(n₁ + 1)/2)/(n₁·n₀). NaN for a patch with no lesion pixel or no other pixel. O(n·P log P), P pixels.
    🔬 Technical: the Mann–Whitney statistic of the map values, lesion against background, within one patch. It depends only
    on the map's order, so any rescaling or added constant leaves it unchanged; a flat map scores ½.

    Hand-derived: map [[3, 1], [2, 2]], mask [[1, 0], [0, 1]]: pairs (3 > 1), (3 > 2), (2 > 1), (2 = 2) → 3.5/4 = 0.875.
    """
    M = np.asarray(maps, float).reshape(len(maps), -1)
    Y = np.asarray(masks).reshape(len(masks), -1).astype(bool)
    n1, n0 = Y.sum(1), (~Y).sum(1)
    R = rankdata(M, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = ((R * Y).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    return np.where((n1 > 0) & (n0 > 0), out, np.nan)


def peak_in_mask(maps, masks) -> np.ndarray:
    """For each patch, the share of the map's hottest pixels that lie inside the lesion (ties at the peak share the credit).

    🗣️ Plain: put a finger on the hottest spot of the map. Score 1 if it lands in the lesion, 0 if not. When several pixels
    tie for hottest, the score is the share of them inside the lesion, so a blank map scores the lesion's share of the patch.
    💻 Developer: maps, masks (n, H, W). top = pixels within 1e-12 of the patch's maximum; returns mean(mask[top]) per
    patch, (n,). O(n·pixels).
    🔬 Technical: the pointing game with ties resolved by averaging rather than by array order, so the score does not
    depend on which tied pixel np.argmax would return.

    Hand-derived: map [[3, 1], [3, 2]], mask [[1, 0], [0, 0]]: two pixels tie at 3, one inside → 0.5. A flat 2 × 2 map with a
    one-pixel lesion → 0.25.
    """
    M = np.asarray(maps, float).reshape(len(maps), -1)
    Y = np.asarray(masks).reshape(len(masks), -1).astype(float)
    top = M >= M.max(1, keepdims=True) - 1e-12
    return (top * Y).sum(1) / top.sum(1)


def top_pixels(maps, k, seed: int = SEED) -> np.ndarray:
    """For each patch, the k pixels the map ranks highest, ties broken at random.

    🗣️ Plain: list the pixels from hottest to coldest and keep the first k; when pixels tie, a coin decides their order.
    💻 Developer: maps (n, H, W); k an int or (n,) ints. A random key from default_rng(seed) orders ties; np.lexsort on
    (key, −map). Returns bool (n, H, W) with exactly k[i] True in patch i. O(n·P log P).
    🔬 Technical: the deletion test's choice of pixels (Samek et al. 2017): replacing the map's top pixels and watching the
    score fall measures how far the map follows the network, not where the lesion is.

    Hand-derived: map [[3, 1], [2, 0]], k = 2 → [[True, False], [True, False]]; k = 0 → all False.
    """
    M = np.asarray(maps, float)
    n, shape = len(M), M.shape[1:]
    flat = M.reshape(n, -1)
    k = np.broadcast_to(np.asarray(k, int), (n,))
    key = np.random.default_rng(seed).random(flat.shape)
    order = np.lexsort((key, -flat), axis=1)
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(flat.shape[1])[None].repeat(n, 0), 1)
    return (rank < k[:, None]).reshape(n, *shape)
