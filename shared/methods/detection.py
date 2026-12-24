"""shared.methods.detection — finding every lesion on a scan and drawing a box round each, from scratch in NumPy
(module 16, Beyond Classification, 16.03.02): a one-stage grid detector in the spirit of YOLOv3 (Redmon and Farhadi
2018), whose last map has one cell per stride × stride block of the scan and, at each cell, for each of A prior boxes
(anchors), a score that a lesion is there and four numbers that move and stretch the prior into a box; priors chosen by
k-means on the training boxes' widths and heights with 1 − IoU as the distance (YOLO9000); greedy non-maximum
suppression (NMS), which drops a box that overlaps a higher-scored one; average precision at an overlap line (AP50);
and a reader's rule that boxes each bright blob, the yardstick for the error analysis.

Conventions. A box is (x0, y0, x1, y1) in pixels, x the column, x1 and y1 one past the last pixel, so a lesion that
covers only column 3 of row 5 is (3, 5, 4, 6) and its width is x1 − x0. X is scans × rows × columns (one channel), with
sides divisible by the stride 2^pools. A net is a dict: 'conv', one [K (F, C, 3, 3), c (F,)] per block, each block a
same-padded 3 × 3 convolution and ReLU, the first 'pools' of them followed by 2 × 2 max-pooling; 'head',
[W (A·5, F_last), b (A·5,)], a 1 × 1 convolution; 'anchors' (A, 2), widths and heights in pixels; 'stride' = 2^pools. The head's five numbers per prior are
(t_o, t_x, t_y, t_w, t_h). Truth is a list with one (m_s, 4) array of boxes per scan (m_s may be 0). Detections are a
list with one (boxes (d_s, 4), scores (d_s,)) pair per scan.

Cost: a block on n scans whose maps are h × w, C → F channels, is O(n·h·w·F·C·9); with widths doubling and a pool
between blocks, every block costs about the same; the head is O(n·G²·A·5·F), G = H/stride. Backward is about twice the
forward. Memory is mostly the unrolled 3 × 3 windows each block keeps for backward, n·h·w·C·9 numbers a block.
Widths (8, 16, 32) with two pools on 40 × 40 scans: 115,200 + 460,800 + 460,800 = 1,036,800 multiply-adds a scan,
plus 48,000 for a three-prior head on its 10 × 10 grid; windows 14,400 + 28,800 + 14,400 = 57,600 numbers a scan."""
from __future__ import annotations

import copy

import numpy as np
from scipy import ndimage

from .architectures import _conv, _conv_back
from .autoencoders import adam_step
from .segmentation import _pool2, _pool2_back

__all__ = ["box_iou", "shape_iou", "kmeans_anchors", "nms", "assign", "yolo_init", "yolo_forward", "yolo_loss_grad",
           "yolo_fit", "yolo_detect", "match", "average_precision", "operating_point", "blob_boxes"]

SEED = 42


def _sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def box_iou(A, B) -> np.ndarray:
    """How much each box of one set overlaps each box of another: the shared area over the area either covers.

    🗣️ Plain: lay two boxes on top of each other. Count the pixels both cover, and divide by the pixels at least one
    covers. Two boxes in the same place score 1, two that do not touch score 0. This is *IoU*, intersection over
    union, and it is how a drawn box is judged against the true one: at IoU 0.5 or more, it counts as found.
    💻 Developer: A (n, 4), B (m, 4), (x0, y0, x1, y1). Intersection max(0, min(x1) − max(x0))·max(0, min(y1) −
    max(y0)), broadcast to (n, m); union = area_A + area_B − intersection. Returns (n, m); 0 where the union is 0.
    O(n·m) time and memory.
    🔬 Technical: the Jaccard index of the two rectangles as point sets; 1 − IoU is a metric on boxes. It is invariant
    to a common shift or scaling of both boxes, so a one-pixel error costs a small box more IoU than a large one.

    Hand-derived: (0, 0, 2, 2) against (1, 1, 3, 3): shared 1, either 4 + 4 − 1 = 7, IoU 1/7; against itself 1;
    against (5, 5, 6, 6) 0.
    """
    A, B = np.atleast_2d(np.asarray(A, float)), np.atleast_2d(np.asarray(B, float))
    w = np.clip(np.minimum(A[:, None, 2], B[None, :, 2]) - np.maximum(A[:, None, 0], B[None, :, 0]), 0, None)
    h = np.clip(np.minimum(A[:, None, 3], B[None, :, 3]) - np.maximum(A[:, None, 1], B[None, :, 1]), 0, None)
    inter = w * h
    union = ((A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1]))[:, None] + ((B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]))[None] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def shape_iou(wh, anchors) -> np.ndarray:
    """How alike two box shapes are, with their centres laid on each other: IoU of width × height alone.

    🗣️ Plain: forget where each box is; put the two on the same centre and ask how much they overlap. A tall thin
    box and a short wide one of the same area overlap little; two boxes of the same shape, whatever their size,
    overlap fully only when they are the same size. This is how a lesion is given to the prior box it most resembles.
    💻 Developer: wh (n, 2), anchors (A, 2). Intersection min(w, p_w)·min(h, p_h); union w·h + p_w·p_h − intersection.
    Returns (n, A). O(n·A).
    🔬 Technical: box_iou of the two boxes centred at the origin. YOLO9000 clusters training boxes with d = 1 − this
    (Redmon and Farhadi 2017), so that, unlike Euclidean distance on (w, h), a large box's error does not outweigh a
    small one's.

    Hand-derived: (2, 2) against (4, 1): shared 2·1 = 2, either 4 + 4 − 2 = 6, IoU 1/3; against (2, 2) 1; (4, 8)
    against (4, 4) 16/32 = 0.5.
    """
    wh, P = np.atleast_2d(np.asarray(wh, float)), np.atleast_2d(np.asarray(anchors, float))
    inter = np.minimum(wh[:, None, 0], P[None, :, 0]) * np.minimum(wh[:, None, 1], P[None, :, 1])
    return inter / (wh[:, None, 0] * wh[:, None, 1] + P[None, :, 0] * P[None, :, 1] - inter)


def kmeans_anchors(wh, k: int, iters: int = 300, seed: int = SEED) -> np.ndarray:
    """k prior box shapes from the training boxes: k-means on width and height, with 1 − IoU as the distance.

    🗣️ Plain: line up every true box from the training scans by its shape only. Pick k of them at random as the first
    guesses; give every box to the guess whose shape it overlaps most; move each guess to the average width and height
    of the boxes it was given; repeat until nothing moves. The k shapes left are the *priors* (anchors): typical lesion
    boxes, from which the detector only has to stretch a little.
    💻 Developer: wh (n, 2). C = k distinct rows of wh (default_rng(seed)); repeat: a = argmax shape_iou(wh, C);
    C_j = mean of wh[a == j] (an empty cluster keeps its centre) until a stops changing or `iters`. Returns (k, 2),
    smallest area first. O(iters·n·k).
    🔬 Technical: Lloyd's algorithm with d(box, centroid) = 1 − IoU (YOLO9000, section 2); the mean is not the
    minimiser of that distance, so this is the heuristic the paper used, not exact k-medoids, and it reaches a local
    optimum that depends on the start. YOLOv3 used k = 9 on COCO, three per scale.

    Hand-derived: boxes (1, 1), (1, 1), (4, 4), (4, 4), k = 2: priors (1, 1) and (4, 4); k = 1: the mean (2.5, 2.5).
    """
    wh = np.asarray(wh, float)
    rng = np.random.default_rng(seed)
    uniq = np.unique(wh, axis=0)
    C = uniq[rng.choice(len(uniq), size=min(k, len(uniq)), replace=False)].copy()
    a = None
    for _ in range(iters):
        new = shape_iou(wh, C).argmax(1)
        if a is not None and np.array_equal(new, a):
            break
        a = new
        for j in range(len(C)):
            if (a == j).any():
                C[j] = wh[a == j].mean(0)
    return C[np.argsort(C.prod(1), kind="stable")]


def nms(boxes, scores, iou_line: float = 0.5) -> np.ndarray:
    """Greedy non-maximum suppression: keep the highest-scored box, drop every box that overlaps it by more than the
    line, and repeat with what is left.

    🗣️ Plain: a detector often draws several boxes round one lesion, from neighbouring cells or priors. Take the box
    it is surest of; cross out every other box that overlaps it by more than the line (IoU above, say, 0.5) as a
    copy of the same lesion; take the surest box left, and so on. The catch: two real lesions that touch can overlap
    by more than the line too, and then one of them is crossed out.
    💻 Developer: order = argsort(−scores, stable); while order: keep i = order[0]; order = [j for j in order[1:] if
    box_iou(i, j) ≤ iou_line]. Returns the kept indices, best first. iou_line ≥ 1 keeps every box. O(d²) worst case.
    🔬 Technical: greedy NMS (as in R-CNN, Girshick et al. 2014, and every YOLO); not differentiable and not part of
    training. With equal scores the earlier box is kept. A box is dropped only by a kept box, never by one already
    dropped.

    Hand-derived: A (0, 0, 4, 4) 0.9, B (1, 0, 5, 4) 0.8 (IoU with A 12/20 = 0.6), C (10, 10, 12, 12) 0.7: at line
    0.5 keep A, C; at 0.7 keep A, B, C.
    """
    boxes, scores = np.asarray(boxes, float).reshape(-1, 4), np.asarray(scores, float).ravel()
    order = np.argsort(-scores, kind="stable")
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        order = order[1:][box_iou(boxes[i], boxes[order[1:]])[0] <= iou_line]
    return np.array(keep, dtype=int)


def assign(truth, anchors, stride: int, grid: int) -> dict:
    """Which cell and prior is responsible for each true box, and the numbers the head should output there.

    🗣️ Plain: each lesion is handed to one grid cell, the one its centre falls in, and within that cell to the prior
    whose shape it most resembles. That slot is taught to say "lesion here" and how to move and stretch its prior onto
    the lesion's box. If two lesions want the same slot, only the first gets it; the second is never trained for,
    though another prior or a neighbouring cell may still put a box on it.
    💻 Developer: truth: list of (m_s, 4). For box s, b: centre (cx, cy), i = ⌊cy/stride⌋, j = ⌊cx/stride⌋ (clipped
    to the grid), a = argmax shape_iou((w, h), anchors); targets g = (cx/stride − j, cy/stride − i, log(w/p_w),
    log(h/p_h)). Returns {'obj' (n, G, G, A) bool, 'g' (n, G, G, A, 4), 'slot' (Σm, 4) int rows (s, i, j, a),
    'lost' (Σm,) bool, true for a box whose slot was already taken}. O(Σm·A).
    🔬 Technical: YOLOv3's rule (section 2.1): one prior per truth, the one of highest shape IoU, in the cell holding
    the centre. A slot holds one box, so a cell with A priors can report at most A lesions, and two lesions of the same
    best prior whose centres share a cell cannot both be targets.

    Hand-derived: truth (2, 2, 6, 10) on a 16 × 16 scan, stride 8, priors (4, 4) and (4, 8): centre (4, 6), cell
    (0, 0); shape IoUs 0.5 and 1, so prior 1; g = (0.5, 0.75, 0, 0).
    """
    P = np.asarray(anchors, float)
    n, A = len(truth), len(P)
    obj, g = np.zeros((n, grid, grid, A), bool), np.zeros((n, grid, grid, A, 4))
    slots, lost = [], []
    for s, T in enumerate(truth):
        for b in np.asarray(T, float).reshape(-1, 4):
            w, h = b[2] - b[0], b[3] - b[1]
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            i, j = min(int(cy // stride), grid - 1), min(int(cx // stride), grid - 1)
            a = int(shape_iou([[w, h]], P)[0].argmax())
            slots.append((s, i, j, a))
            lost.append(bool(obj[s, i, j, a]))
            if not obj[s, i, j, a]:
                obj[s, i, j, a] = True
                g[s, i, j, a] = (cx / stride - j, cy / stride - i, np.log(w / P[a, 0]), np.log(h / P[a, 1]))
    return {"obj": obj, "g": g, "slot": np.array(slots, int).reshape(-1, 4), "lost": np.array(lost, bool)}


def yolo_init(widths=(8, 16, 32), anchors=((8.0, 8.0),), pools=None, prior: float = 0.01, seed: int = SEED) -> dict:
    """A fresh grid detector: convolution blocks that halve the scan, then a 1 × 1 head with five numbers per prior.

    🗣️ Plain: each block reads the scan with small stencils, and the first blocks halve it, so after two halvings
    each position of the map stands for a 4 × 4 block of pixels: a *grid cell*. At every cell the head gives, for each prior, a score
    for "a lesion is centred here" and four numbers that place and size the box. The scores start low, at about 1 in
    100, because most cells hold no lesion.
    💻 Developer: conv[l]: K (w_l, w_{l−1}, 3, 3) ~ N(0, 2/(9·w_{l−1})), w_{−1} = 1, c = 0; head W (A·5, w_last) ~
    N(0, 0.01²), b = 0 except each prior's objectness bias log(prior/(1 − prior)). pools (default len(widths)) blocks
    are followed by pooling; stride = 2^pools.
    default_rng(seed); the blocks are drawn before the head, so nets with different numbers of priors share their
    blocks' starting weights. O(weights).
    🔬 Technical: He initialisation for the ReLU blocks; the objectness bias is the prior-probability start of Lin et
    al. (2017, RetinaNet), so the first steps are not spent pushing thousands of empty slots down.

    Hand-derived: widths (2,), one prior: K 18 + c 2 + W 10 + b 5 = 35 numbers, stride 2, objectness bias
    log(0.01/0.99) = −4.5951; widths (8, 16, 32), three priors: 80 + 1,168 + 4,640 + 495 = 6,383.
    """
    rng = np.random.default_rng(seed)
    conv, C = [], 1
    for F in widths:
        conv.append([rng.normal(0, np.sqrt(2 / (9 * C)), (int(F), C, 3, 3)), np.zeros(int(F))])
        C = int(F)
    P = np.asarray(anchors, float).reshape(-1, 2)
    b = np.zeros(5 * len(P))
    b[0::5] = np.log(prior / (1 - prior))
    pools = len(widths) if pools is None else int(pools)
    return {"conv": conv, "head": [rng.normal(0, 0.01, (5 * len(P), C)), b], "anchors": P, "stride": 2 ** pools,
            "pools": pools}


def _flat(net) -> list:
    return [a for lv in net["conv"] for a in lv] + list(net["head"])


def yolo_forward(net, X) -> dict:
    """The head's raw numbers at every cell and prior, the boxes and scores they decode to, and what backward needs.

    🗣️ Plain: run the scan through the blocks to the grid; at each cell and prior read five numbers. The first, put
    through the sigmoid, is the score. The next two, also through the sigmoid, place the box's centre somewhere
    inside that cell, never outside it. The last two stretch the prior's width and height by e to their power, so 0
    means "the prior as it is".
    💻 Developer: h = X[..., None]; per block h = ReLU(conv(h)), pooled for the first net['pools']; T = h·Wᵀ + b
    reshaped (n, G, G, A, 5). b_x =
    (σ(t_x) + j)·stride, b_y = (σ(t_y) + i)·stride, b_w = p_w·e^{t_w}, b_h = p_h·e^{t_h}; boxes (n, G, G, A, 4) as
    (b_x ∓ b_w/2, b_y ∓ b_h/2); scores σ(t_o). Returns {'t', 'boxes', 'scores', 'cache'}. O(n·H·W·w₀·9·len(widths)).
    🔬 Technical: YOLOv3's parametrisation (Figure 2): the sigmoid bounds the centre to its cell, which the paper
    found more stable than linear offsets; widths are log-scale offsets from cluster priors. Single scale: no feature
    pyramid.

    Hand-derived: widths (1,), every weight 0, one prior (2, 2), a 4 × 4 scan: grid 2 × 2, stride 2; every t is 0, so
    each box is its cell, cell (0, 0) (0, 0, 2, 2) and cell (1, 1) (2, 2, 4, 4), score 0.5.
    """
    h = np.asarray(X, float)[..., None]
    cache = []
    for l, (K, c) in enumerate(net["conv"]):
        Z, Pw = _conv(h, K, c)
        a = np.maximum(Z, 0)
        p, idx = _pool2(a) if l < net["pools"] else (a, None)
        cache.append((Pw, Z, h.shape, idx, a.shape))
        h = p
    n, G = h.shape[0], h.shape[1]
    W, b = net["head"]
    P, s = net["anchors"], net["stride"]
    T = (h @ W.T + b).reshape(n, G, G, len(P), 5)
    jj, ii = np.meshgrid(np.arange(G), np.arange(G))
    bx = (_sigmoid(T[..., 1]) + jj[None, :, :, None]) * s
    by = (_sigmoid(T[..., 2]) + ii[None, :, :, None]) * s
    bw, bh = P[:, 0] * np.exp(np.clip(T[..., 3], -10, 10)), P[:, 1] * np.exp(np.clip(T[..., 4], -10, 10))
    boxes = np.stack([bx - bw / 2, by - bh / 2, bx + bw / 2, by + bh / 2], -1)
    return {"t": T, "boxes": boxes, "scores": _sigmoid(T[..., 0]), "cache": (cache, h)}


def yolo_loss_grad(net, X, truth, ignore: float = 0.5, lam: float = 1.0, grad: bool = True) -> dict:
    """The detector's loss on a batch of scans and its slope for every weight.

    🗣️ Plain: three fines. Every slot pays a log-loss fine on its score: a slot given a lesion should say yes, every
    other slot no, except that a slot whose current box already overlaps a lesion well (IoU above 0.5) but was not
    given it is let off, so it is not punished for a near-copy. A slot given a lesion also pays the squared error of
    its four box numbers. The blame then runs back through the head and the blocks, as in any network.
    💻 Developer: tg = assign(truth, anchors, stride, G). ignore mask: not obj and max box_iou(decoded box, scan's
    truths) > ignore. L = (1/n)[Σ_{not ignored} BCE(σ(t_o), obj) + lam·Σ_obj ((σ(t_x) − g_x)² + (σ(t_y) − g_y)² +
    (t_w − g_w)² + (t_h − g_h)²)]. Slopes: (σ(t_o) − obj) on scores, 2·lam·(σ − g)·σ(1 − σ) on t_x, t_y, 2·lam·(t − g)
    on t_w, t_h; then back through the head, pooling (to the maximum's position), ReLU and each convolution. Returns
    {'loss', 'grads' (list like _flat(net); None if grad is False), 'lost' (count)}. About twice the forward
    cost.
    🔬 Technical: YOLOv3 (section 2.1): squared error on the box, logistic objectness, one prior per truth, predictions
    that overlap a truth by more than 0.5 but are not its prior ignored for objectness. The centre's error is taken on
    σ(t_x), not t_x, since its target can be 0. No class term: one class, lesion.

    Hand-derived: the zero net of yolo_forward (stride 2, prior (2, 2), 4 × 4 scan) with one truth (0, 0, 2, 2): cell
    (0, 0)'s box is the truth, so its box error is 0; the other three boxes miss it (IoU 0), so none is ignored;
    L = 4·log 2 = 2.7726; the objectness bias's slope is −0.5 + 3 × 0.5 = 1.0.
    """
    f = yolo_forward(net, X)
    T, n = f["t"], len(X)
    G, A = T.shape[1], T.shape[3]
    tg = assign(truth, net["anchors"], net["stride"], G)
    obj, g = tg["obj"], tg["g"]
    m = max([len(np.asarray(t).reshape(-1, 4)) for t in truth] + [1])
    TB = np.full((n, m, 4), np.nan)
    for s, t in enumerate(truth):
        t = np.asarray(t, float).reshape(-1, 4)
        TB[s, :len(t)] = t
    B = f["boxes"].reshape(n, -1, 4)
    best = np.zeros(B.shape[:2])
    for k in range(m):
        ok = ~np.isnan(TB[:, k, 0])
        if ok.any():
            best[ok] = np.maximum(best[ok], np.array([box_iou(B[s], TB[s, k])[:, 0] for s in np.flatnonzero(ok)]))
    use = obj | ~(best.reshape(obj.shape) > ignore)
    po = f["scores"]
    L_obj = -(obj * np.log(np.clip(po, 1e-12, 1)) + (~obj) * np.log(np.clip(1 - po, 1e-12, 1)))[use].sum()
    sx = _sigmoid(T[..., 1:3])
    ex, ew = sx - g[..., :2], T[..., 3:5] - g[..., 2:]
    L_box = lam * ((ex ** 2).sum(-1) + (ew ** 2).sum(-1))[obj].sum()
    if not grad:
        return {"loss": (L_obj + L_box) / n, "grads": None, "lost": int(tg["lost"].sum())}
    dT = np.zeros_like(T)
    dT[..., 0] = (po - obj) * use
    dT[..., 1:3] = 2 * lam * ex * sx * (1 - sx) * obj[..., None]
    dT[..., 3:5] = 2 * lam * ew * obj[..., None]
    dT /= n
    cache, h = f["cache"]
    W = net["head"][0]
    D = dT.reshape(n, G, G, A * 5)
    grads_head = [np.tensordot(D, h, ([0, 1, 2], [0, 1, 2])), D.sum((0, 1, 2))]
    dh, grads_conv = D @ W, []
    for (K, c), (Pw, Z, shape, idx, ashape) in zip(net["conv"][::-1], cache[::-1]):
        da = (dh if idx is None else _pool2_back(dh, idx, ashape)) * (Z > 0)
        dh, dK, dc = _conv_back(da, Pw, K, shape)
        grads_conv = [dK, dc] + grads_conv
    return {"loss": (L_obj + L_box) / n, "grads": grads_conv + grads_head, "lost": int(tg["lost"].sum())}


def yolo_fit(X, truth, widths=(8, 16, 32), anchors=((8.0, 8.0),), pools=None, epochs: int = 20, batch: int = 32,
             lr: float = 0.003, lam: float = 1.0, X_val=None, truth_val=None, seed: int = SEED) -> dict:
    """Train the grid detector by mini-batches with Adam, keeping the epoch whose loss on held-back scans was lowest.

    🗣️ Plain: show the detector a batch of scans with their true boxes, fine it, nudge every weight to shrink the
    fine, and go on to the next batch; one pass through every scan is an *epoch*. After each epoch the fine is worked
    out on scans it never trained on, and the detector kept is the one from the epoch where that fine was smallest.
    💻 Developer: net = yolo_init(widths, anchors, pools, seed=seed); each epoch a permutation (default_rng(seed)); per batch
    yolo_loss_grad(lam), adam_step(lr); 'loss' is the epoch's mean batch loss (the start's on all scans), 'val' the
    loss on X_val after each epoch. Returns {'net' (lowest
    held-back loss, or the last), 'last', 'loss' (epochs + 1,), 'val' or None, 'best'}. O(epochs·n·cost of a scan).
    🔬 Technical: Adam (Kingma and Ba 2015) at a constant rate; no convergence guarantee on this non-convex loss. No
    augmentation, batch norm or multi-scale training (YOLOv3 used all three). The same seed gives the same starting
    blocks and batch order for every set of priors, so arms trained on the same scans are paired.

    Hand-derived: epochs = 0 returns the starting net ('loss' of length 1, 'best' 0). On 48 scans of 16 × 16 with one
    bright 4 × 4 square each, widths (4, 8), prior (4, 4), 40 epochs at lr 0.01 in batches of 8 reach AP50 above 0.9
    on 24 new scans.
    """
    X = np.asarray(X, float)
    rng = np.random.default_rng(seed)
    net = yolo_init(widths, anchors, pools, seed=seed)
    params, state = _flat(net), {}

    def lossof(A, T):
        return float(sum(yolo_loss_grad(net, A[i:i + 256], T[i:i + 256], lam=lam, grad=False)["loss"] * len(A[i:i + 256])
                         for i in range(0, len(A), 256)) / len(A))
    hist = [lossof(X, truth)]
    val = [lossof(np.asarray(X_val, float), truth_val)] if X_val is not None else None
    best, best_net = 0, copy.deepcopy(net)
    for epoch in range(1, epochs + 1):
        order, run = rng.permutation(len(X)), 0.0
        for i in range(0, len(X), batch):
            idx = order[i:i + batch]
            r = yolo_loss_grad(net, X[idx], [truth[j] for j in idx], lam=lam)
            run += r["loss"] * len(idx)
            adam_step(params, r["grads"], state, lr)
        hist.append(run / len(X))
        if val is not None:
            val.append(lossof(np.asarray(X_val, float), truth_val))
            if val[-1] < val[best]:
                best, best_net = epoch, copy.deepcopy(net)
    if val is None:
        best, best_net = epochs, copy.deepcopy(net)
    return {"net": best_net, "last": net, "loss": np.array(hist), "val": None if val is None else np.array(val),
            "best": best}


def yolo_detect(net, X, iou_line=0.5, min_score: float = 0.01, batch: int = 500) -> list:
    """Every box the detector draws on each scan, with its score, after NMS.

    🗣️ Plain: decode every cell's and prior's box, throw away those it is almost sure are empty (score under 0.01),
    trim each box to the scan's edges, then remove copies with non-maximum suppression at the chosen overlap line.
    What is left is the detector's list for that scan, surest first; a line on the score decides which to show.
    💻 Developer: yolo_forward in chunks; per scan boxes (G·G·A, 4) clipped to [0, side], scores; keep score ≥
    min_score; nms(·, iou_line) unless iou_line is None. Returns a list of (boxes (d, 4), scores (d,)) per scan.
    O(n·cost of a scan + Σ d²).
    🔬 Technical: post-processing only; the training loss never sees NMS. min_score affects AP only through boxes
    below 0.01, which come last in the ranking.

    Hand-derived: the zero net of yolo_forward on a 4 × 4 scan: four boxes, score 0.5 each, none overlapping, so NMS
    at 0.5 keeps all four; at min_score 0.6 none is kept.
    """
    X = np.asarray(X, float)
    H, W = X.shape[1], X.shape[2]
    out = []
    for i in range(0, len(X), batch):
        f = yolo_forward(net, X[i:i + batch])
        Bx, Sc = f["boxes"].reshape(len(f["boxes"]), -1, 4), f["scores"].reshape(len(f["boxes"]), -1)
        for b, sc in zip(Bx, Sc):
            b = np.clip(b, 0, [W, H, W, H])
            k = sc >= min_score
            b, sc = b[k], sc[k]
            keep = np.argsort(-sc, kind="stable") if iou_line is None else nms(b, sc, iou_line)
            out.append((b[keep], sc[keep]))
    return out


def match(dets, truth, iou_line: float = 0.5) -> dict:
    """Which drawn boxes found a lesion and which lesions were found, scan by scan, surest box first.

    🗣️ Plain: on each scan, take the boxes from surest to least sure. Each box claims the lesion it overlaps most,
    among those not yet claimed, if that overlap reaches the line (IoU 0.5): a *hit*. Otherwise it is a *false
    alarm*, and a second box on a lesion already claimed is a false alarm too: a duplicate. A lesion no box claimed is
    a *miss*.
    💻 Developer: dets: list of (boxes, scores); truth: list of (m, 4). Per scan, detections in score order (stable);
    J = box_iou(dets, truth); each takes argmax over unclaimed J if ≥ iou_line. Returns flat arrays: detections 'scan',
    'score', 'hit' (bool), 'truth' (claimed index in its scan or −1), 'iou' (best IoU with any truth); lesions
    'tscan', 'tscore' (score of the box that claimed it, NaN if none), 'tiou' (best IoU with any box). O(Σ d·m).
    🔬 Technical: the PASCAL VOC rule (Everingham et al. 2010): greedy by score, one detection per truth. Because the
    claim goes in score order, the hits above a score line do not depend on the boxes below it, so one matching serves
    every line.

    Hand-derived: one lesion (0, 0, 2, 2); boxes (0, 0, 2, 2) 0.9, (0, 0, 2, 2) 0.8, (5, 5, 6, 6) 0.7: hit, duplicate,
    false alarm; the lesion's score 0.9.
    """
    D = {k: [] for k in ("scan", "score", "hit", "truth", "iou", "tscan", "tscore", "tiou")}
    for s, ((b, sc), T) in enumerate(zip(dets, truth)):
        b, sc, T = np.asarray(b, float).reshape(-1, 4), np.asarray(sc, float).ravel(), np.asarray(T, float).reshape(-1, 4)
        o = np.argsort(-sc, kind="stable")
        b, sc = b[o], sc[o]
        J = box_iou(b, T) if len(b) and len(T) else np.zeros((len(b), len(T)))
        free, tscore = np.ones(len(T), bool), np.full(len(T), np.nan)
        for d in range(len(b)):
            cand = np.where(free, J[d], -1.0)
            t = int(cand.argmax()) if len(T) else -1
            hit = len(T) > 0 and cand[t] >= iou_line
            if hit:
                free[t], tscore[t] = False, sc[d]
            D["scan"].append(s); D["score"].append(sc[d]); D["hit"].append(hit); D["truth"].append(t if hit else -1)
            D["iou"].append(J[d].max() if len(T) else 0.0)
        D["tscan"] += [s] * len(T); D["tscore"] += list(tscore); D["tiou"] += list(J.max(0) if len(b) else np.zeros(len(T)))
    return {k: np.array(v, dtype=bool if k == "hit" else (int if k in ("scan", "truth", "tscan") else float)) for k, v in D.items()}


def average_precision(dets, truth, iou_line: float = 0.5, weights=None, matched=None) -> float:
    """Average precision: how well the boxes, ranked by score over every scan, put hits before false alarms.

    🗣️ Plain: rank every box from every scan, surest first. Walk down the list: *recall* is the share of all lesions
    found so far, *precision* the share of boxes so far that were hits. AP is the average precision over the walk,
    taken as recall climbs from 0 to its last value. 1 means every lesion was found before any false alarm; a
    lesion never found caps it below 1. AP50 is AP with a hit meaning IoU 0.5 or more.
    💻 Developer: r = matched or match(dets, truth, iou_line); w = weights (one per scan, default 1) given to each
    scan's boxes and lesions; sort by score (stable); tp = cumsum(w·hit), fp = cumsum(w·~hit); recall = tp/Σw_lesions,
    precision = tp/(tp + fp); precision made non-increasing from the right; AP = Σ Δrecall·precision. Bootstrap counts
    as weights resample scans without matching again. O(D log D). NaN when there are no lesions.
    🔬 Technical: the all-point interpolated AP of PASCAL VOC 2010 onwards; COCO's AP averages it over IoU lines 0.5
    to 0.95 and 101 recall points. Pooled over scans, so a scan with many lesions weighs more.

    Hand-derived: one lesion; a hit at 0.9 then two false alarms: AP 1.0. A false alarm at 0.9 then the hit at 0.8:
    precision 0.5 at recall 1, AP 0.5. Two scans of one lesion each: scan 1 a hit at 0.9 and a false alarm at 0.8,
    scan 2 a hit at 0.7: AP 0.5·1 + 0.5·2/3 = 0.8333; weights (0, 1), scan 2 alone: 1.0.
    """
    r = match(dets, truth, iou_line) if matched is None else matched
    w = np.ones(len(truth)) if weights is None else np.asarray(weights, float)
    m = w[r["tscan"]].sum()
    if m == 0:
        return float("nan")
    o = np.argsort(-r["score"], kind="stable")
    hit, wd = r["hit"][o], w[r["scan"][o]]
    tp, fp = np.cumsum(wd * hit), np.cumsum(wd * ~hit)
    rec = np.r_[0.0, tp / m]
    prec = np.r_[1.0, tp / np.where(tp + fp > 0, tp + fp, 1)]
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.sum(np.diff(rec) * prec[1:]))


def operating_point(dets, truth, line: float, iou_line: float = 0.5) -> dict:
    """What a clinician would see at one score line: lesions found, false alarms, and scans flagged or cleared.

    🗣️ Plain: show only boxes scored at or above the line. *Sensitivity* is the share of lesions with a box that
    hits them; false alarms are counted per scan. A scan is *flagged* if any box is shown: scan sensitivity is the
    share of scans with a lesion that are flagged, scan *specificity* the share of clear scans (no lesion) left
    unflagged.
    💻 Developer: r = match(dets, truth, iou_line). sens = mean(tscore ≥ line); fa_per_scan = Σ(~hit & score ≥ line)/n;
    flagged_s = any score ≥ line on scan s; scan_sens over scans with m_s > 0, scan_spec over m_s = 0; mean_iou, the
    mean IoU of the hits shown. Returns a dict. O(D).
    🔬 Technical: free-response operating characteristic (FROC) coordinates (lesion sensitivity against false
    positives per image, Chakraborty 1989) plus the per-scan 2 × 2 table. A scan flagged for a false alarm while its
    lesion is missed still counts as flagged.

    Hand-derived: scan 0 one lesion, claimed at 0.8; scan 1 clear, a false alarm at 0.6. At line 0.7: sensitivity 1,
    0 false alarms a scan, scan sensitivity 1, specificity 1; at 0.5: 0.5 a scan, specificity 0. A lesion no box
    claimed is never found, even at line −∞.
    """
    r = match(dets, truth, iou_line)
    n = len(truth)
    shown = r["score"] >= line
    m = np.array([len(np.asarray(t).reshape(-1, 4)) for t in truth])
    flagged = np.zeros(n, bool)
    flagged[r["scan"][shown]] = True
    found = ~np.isnan(r["tscore"]) & (np.nan_to_num(r["tscore"], nan=0.0) >= line)
    hits = shown & r["hit"]
    return {"sens": float(found.mean()) if len(found) else float("nan"), "fa_per_scan": float((shown & ~r["hit"]).sum() / n),
            "scan_sens": float(flagged[m > 0].mean()) if (m > 0).any() else float("nan"),
            "scan_spec": float(1 - flagged[m == 0].mean()) if (m == 0).any() else float("nan"),
            "mean_iou": float(r["iou"][hits].mean()) if hits.any() else float("nan"), "found": int(found.sum()),
            "lesions": int(len(found)), "false_alarms": int((shown & ~r["hit"]).sum())}


def blob_boxes(X, line: float, size: int = 3) -> list:
    """A reader's rule with no learning: smooth the scan, keep pixels brighter than its median by the line, and box
    each connected blob.

    🗣️ Plain: what a careful reader with a ruler might do. Blur the scan a little so single noisy pixels do not
    count; mark every pixel brighter than the scan's typical (median) brightness by more than a set amount; each patch
    of marked pixels that touch, corners included, is one lesion, boxed by its outermost pixels and scored by how
    bright its brightest point is. Two lesions that touch become one blob, and one box.
    💻 Developer: S = mean filter size × size (edges repeated) − median(S); labels = ndimage.label(S > line, 8-
    connected); per blob: box (min col, min row, max col + 1, max row + 1), score max S. Returns a list of (boxes,
    scores) per scan. O(n·H·W·size²).
    🔬 Technical: a hysteresis-free threshold-and-label segmenter (connected components, Rosenfeld and Pfaltz 1966);
    the line is its one fitted number. Scores are blob heights, not probabilities, so its AP depends on their order
    only.

    Hand-derived: a 7 × 7 scan of zeros with ones at rows 2–3, columns 3–4, size 1, line 0.5: one box (3, 2, 5, 4),
    score 1.
    """
    X = np.asarray(X, float)
    out = []
    for A in X:
        S = ndimage.uniform_filter(A, size, mode="nearest") if size > 1 else A.copy()
        S = S - np.median(S)
        lab, k = ndimage.label(S > line, structure=np.ones((3, 3)))
        boxes, scores = [], []
        for sl, j in zip(ndimage.find_objects(lab), range(1, k + 1)):
            boxes.append((sl[1].start, sl[0].start, sl[1].stop, sl[0].stop))
            scores.append(S[lab == j].max())
        out.append((np.array(boxes, float).reshape(-1, 4), np.array(scores, float)))
    return out
