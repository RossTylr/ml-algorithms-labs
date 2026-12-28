"""shared.methods.robustness — adversarial examples and adversarial training from scratch in NumPy (module 31, 31.07.01):
the smallest change to an image patch that flips a classifier's call, found by one step along the sign of the slope
(the fast gradient sign method, Goodfellow, Shlens and Szegedy 2015), by many small projected steps (projected gradient
descent, Madry et al. 2018), or along a random pattern of the same size; and a network trained on attacked patches.

Conventions. A *score* is a callable f(X, grad=True) for patches X (n, H, W) that returns the logit z (n,) and, if grad,
its slope ∂z/∂X (n, H, W); `cnn_score` wraps a shared.methods.convolution network and `linear_score` a fixed linear
score. The call is 1 (lesion) when z > 0. An attack on a patch is told the class y it must move the patch away from and
works on the *signed margin* m = (2y − 1)·z: the patch is flipped when m < 0. Every change is measured in the largest
change to any one pixel (the L∞ size ε), and every attacked patch is kept inside [lo, hi] (pixel values 0 to 1).

Cost: one slope is one backward pass of the score (about one forward pass of the network); a line search is grid + refine
forward passes; projected gradient descent with K steps is K backward passes; a bisection over ε multiplies that by its
rounds + 1; adversarial training multiplies the cost of each batch by the attack's steps + 1."""
from __future__ import annotations

import numpy as np

from . import attribution as at
from . import convolution as cv
from .autoencoders import adam_step

__all__ = ["cnn_score", "linear_score", "fgsm", "pgd", "line_flip", "pgd_flip", "adversarial_fit"]

SEED = 42


def _sign(y) -> np.ndarray:
    return (2 * np.asarray(y, float) - 1)[:, None, None]


def cnn_score(net, cut: float = 0.0):
    """A convolutional network as a score: its logit for each patch and, if asked, the logit's slope for every pixel.

    🗣️ Plain: the network's lesion score before it is squeezed into a chance (positive means lesion), and for every pixel
    how far that score moves when the pixel is brightened a hair. With a cut-off other than 0, the score is measured from
    that cut-off instead, so that "above 0" still means "called lesion" and an attack aims at the cut-off in use.
    💻 Developer: f(X, grad=True) → (z − cut, dz/dX) from attribution.cnn_backprop; f(X, grad=False) → z − cut from
    convolution.cnn_predict_proba(..., logit=True). O(one forward pass), twice that with the slope.
    🔬 Technical: z = wᵀ GAP(φ(x)) + b with ReLU blocks, so ∂z/∂x is exact back-propagation and constant inside each region
    where no ReLU or max-pool switches. Moving the cut-off to t is the same network with b replaced by b − t: the slope is
    unchanged and the call is 1[z > t].

    Hand-derived: convolution's one-filter network (K = 1, c = −0.5, pool 1, w = 4, b = −1) on [[0, 1], [1, 1]] gives z = 0.5
    and slope [[0, 1], [1, 1]] (attribution.cnn_backprop's example); with cut = 0.2, 0.3 and the same slope.
    """
    def f(X, grad: bool = True):
        X = np.asarray(X, float)
        if not grad:
            return cv.cnn_predict_proba(net, X, logit=True) - cut
        b = at.cnn_backprop(net, X)
        return b["z"] - cut, b["dX"]
    return f


def linear_score(w, b: float = 0.0):
    """A fixed linear score z = Σ w·x + b as a score callable: the case where every attack here can be worked by hand.

    🗣️ Plain: a lesion score that adds up every pixel times its own weight. Its slope for each pixel is just that weight,
    wherever the patch is.
    💻 Developer: f(X, grad=True) → (X·w summed over pixels + b, w broadcast to X's shape). O(n·H·W).
    🔬 Technical: for a linear score the first-order expansion is exact, so the one-step attack of size ε lowers the margin
    by exactly ε‖w‖₁ while no pixel is clipped, the largest drop any change of L∞ size ε can make (Hölder).

    Hand-derived: w = [[1, −2], [0.5, 0]], b = −0.25 on x = [[0.6, 0.2], [0.4, 0.5]]: z = 0.6 − 0.4 + 0.2 − 0.25 = 0.15.
    """
    w = np.asarray(w, float)

    def f(X, grad: bool = True):
        X = np.asarray(X, float)
        z = (X * w).sum((1, 2)) + b
        return (z, np.broadcast_to(w, X.shape).copy()) if grad else z
    return f


def fgsm(score, X, y, eps, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    """One step of size ε on every pixel, each in the direction that pushes the score away from class y.

    🗣️ Plain: work out, for every pixel, whether brightening or darkening it would move the network's answer away from its
    call; then move every pixel by the same small amount ε that way, all at once, in one step.
    💻 Developer: z, g = score(X); X' = clip(X − ε·(2y − 1)·sign(g), lo, hi). ε a number or one per patch. One backward
    pass; memory O(n·H·W).
    🔬 Technical: the fast gradient sign method, δ = ε·sign(∇ₓℓ) for the log loss ℓ, whose slope has the sign of −(2y − 1)·∂z/∂x,
    so the step lowers the signed margin. It maximises the first-order change δ·∇ₓm over ‖δ‖∞ ≤ ε; a pixel whose slope is
    exactly 0 does not move.

    Hand-derived: linear_score's example, y = 1, ε = 0.02: X' = [[0.58, 0.22], [0.38, 0.5]] and z falls from 0.15 to
    0.15 − 0.02·3.5 = 0.08. From [[0, 0.2], [0.4, 0.5]] with ε = 0.1 the first pixel is held at 0: [[0, 0.3], [0.3, 0.5]].
    """
    X = np.asarray(X, float)
    e = np.broadcast_to(np.asarray(eps, float), (len(X),))[:, None, None]
    _, g = score(X)
    return np.clip(X - e * _sign(y) * np.sign(g), lo, hi)


def pgd(score, X, y, eps, steps: int = 20, alpha=None, lo: float = 0.0, hi: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Many small steps, each re-reading the slope, never leaving the box of size ε around the patch: the iterated attack.

    🗣️ Plain: take a small step the way that hurts the network's answer most, look again at which way each pixel should
    now go, step again, and so on, but never let any pixel stray more than ε from where it started. Of all the patches
    visited, keep the one that pushed the answer furthest towards the other class.
    💻 Developer: A = X; K times: z, g = score(A); keep A where (2y − 1)·z is the lowest so far; A ← clip(clip(A − α·(2y −
    1)·sign(g), X − ε, X + ε), lo, hi). Then score the last A too. α = 2.5ε/K unless given (per patch when ε is). Returns
    (the patches kept (n, H, W), their signed margins (n,)). K backward passes + 1 forward; memory O(n·H·W).
    🔬 Technical: projected gradient descent on the margin over B∞(x, ε) ∩ [lo, hi]^d (Madry et al. 2018; the basic iterative
    method of Kurakin, Goodfellow and Bengio 2017), started at x itself, with no random start. With K = 1 and α ≥ ε it is
    the one-step attack. It finds a point of low margin, not the lowest: a margin ≥ 0 does not prove that none exists.

    Hand-derived: on linear_score's example with y = 1, ε = 0.02 and any K, the kept patch is [[0.58, 0.22], [0.38, 0.5]]
    (z = 0.08), the one-step attack's, because the slope never changes; the patch never leaves the box of size 0.02.
    """
    X = np.asarray(X, float)
    e = np.broadcast_to(np.asarray(eps, float), (len(X),))[:, None, None]
    a = 2.5 * e / steps if alpha is None else np.broadcast_to(np.asarray(alpha, float), (len(X),))[:, None, None]
    s = _sign(y)
    A, best, low = X.copy(), X.copy(), np.full(len(X), np.inf)
    for _ in range(steps):
        z, g = score(A)
        m = s[:, 0, 0] * z
        keep = m < low
        best[keep], low[keep] = A[keep], m[keep]
        A = np.clip(np.clip(A - a * s * np.sign(g), X - e, X + e), lo, hi)
    m = s[:, 0, 0] * score(A, grad=False)
    keep = m < low
    best[keep], low[keep] = A[keep], m[keep]
    return best, low


def line_flip(score, X, D, y, top: float = 0.5, grid: int = 101, refine: int = 12, lo: float = 0.0,
              hi: float = 1.0) -> np.ndarray:
    """The smallest size ε at which moving each patch along its own fixed pattern D flips the call: a line search.

    🗣️ Plain: hold one pattern of ups and downs fixed (the slope's signs, or a random pattern), and turn its size up from
    0 until the network changes its mind; report the size at which it first did, or infinity if it never did by `top`.
    💻 Developer: margins (2y − 1)·z(clip(X + ε·D)) on ε = linspace(0, top, grid); the first grid ε with margin < 0 is
    bracketed with the one before and halved `refine` times; returns the upper end (a size that flips), 0 if the patch is
    already on the other side, inf if no grid point flips. (grid + refine) forward passes; memory O(n·H·W).
    🔬 Technical: ε* along the ray, to within top/(grid − 1)/2^refine, assuming the first sign change falls between grid
    points no closer than the spacing (a dip below 0 and back between two grid points is missed). With D = −(2y − 1)·sign(∇z)
    it is the smallest one-step attack that flips; with D a random ±1 pattern it has the same L∞ and L2 size.

    Hand-derived: linear_score's example, y = 1. D = −sign(w) = [[−1, 1], [−1, 0]] lowers z by 3.5ε: ε* = 0.15/3.5 =
    0.042857. D = [[1, 1], [1, 1]] lowers it by 0.5ε: ε* = 0.3.
    """
    X, D = np.asarray(X, float), np.asarray(D, float)
    s = 2 * np.asarray(y, float) - 1
    E = np.linspace(0, top, grid)
    m = np.stack([s * score(np.clip(X + e * D, lo, hi), grad=False) for e in E], 1)
    flip = m < 0
    first = np.where(flip.any(1), flip.argmax(1), -1)
    out = np.full(len(X), np.inf)
    out[first == 0] = 0.0
    idx = np.flatnonzero(first > 0)
    a, b = E[first[idx] - 1], E[first[idx]]
    for _ in range(refine):
        c = (a + b) / 2
        mc = s[idx] * score(np.clip(X[idx] + c[:, None, None] * D[idx], lo, hi), grad=False)
        a, b = np.where(mc < 0, a, c), np.where(mc < 0, c, b)
    out[idx] = b
    return out


def pgd_flip(score, X, y, top: float = 0.5, rounds: int = 12, steps: int = 20, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    """The smallest size ε at which the iterated attack flips each patch, found by halving the range of sizes.

    🗣️ Plain: try the iterated attack with the largest size allowed; if it flips the patch, try half that size, then
    halfway between the last size that flipped and the last that did not, and so on, homing in on the smallest size
    that still flipped.
    💻 Developer: check pgd(..., top, steps) flips (margin < 0), else inf; then `rounds` times: c = (a + b)/2, b ← c where
    pgd(..., c) flips, a ← c where not. Returns b. (rounds + 1)·steps backward passes.
    🔬 Technical: the result is a size at which the attack flipped the patch, so it is an upper bound on the true smallest
    flipping L∞ change, to within top/2^rounds; bisection assumes the attack succeeds at every size above one threshold,
    which projected gradient descent does not guarantee (a larger box with the same number of steps takes larger steps).

    Hand-derived: on linear_score's example with y = 1 the iterated attack flips exactly when ε > 0.15/3.5, so the result
    is 0.042857 to within 0.5/2^12 = 0.000122.
    """
    X = np.asarray(X, float)
    a, b = np.zeros(len(X)), np.full(len(X), float(top))
    ok = pgd(score, X, y, b, steps, lo=lo, hi=hi)[1] < 0
    for _ in range(rounds):
        c = (a + b) / 2
        f = pgd(score, X, y, c, steps, lo=lo, hi=hi)[1] < 0
        a, b = np.where(f, a, c), np.where(f, c, b)
    return np.where(ok, b, np.inf)


def adversarial_fit(X, y, eps: float, blocks=((16, 5, 2),), steps: int = 7, epochs: int = 15, batch: int = 32,
                    lr: float = 0.01, warmup: int = 0, clean: float = 0.0, seed: int = SEED) -> dict:
    """Train a convolutional network on patches the iterated attack has just altered, so that small changes stop flipping it.

    🗣️ Plain: as the network learns, every handful of training patches is first attacked, each pushed as hard as a change
    of size ε allows towards the wrong answer, and the network is then corrected on the altered patches (and, if asked, on
    some unaltered ones too). It learns to give the right answer anywhere within ε of each training patch.
    💻 Developer: net = cnn_init(blocks, H, seed); each epoch a permutation (default_rng(seed)), per batch of `batch`:
    ε_t = ε·min(1, t/(warmup·batches per epoch)) at batch t (ε throughout if warmup = 0); A = pgd(score, Xb, yb, ε_t, steps)
    against the true labels; the first round(clean·batch) patches of the batch are left unaltered; g = cnn_loss_grad(net, A,
    yb); adam_step(lr). Returns {'net', 'loss' (epochs,): mean training loss on the batches as trained, 'eps' (epochs,): ε
    at each epoch's last batch}. O(epochs·n·(steps + 1)·cost of one patch). With ε = 0 it is convolution.cnn_fit, weight for
    weight.
    🔬 Technical: min over θ of E[max over ‖δ‖∞ ≤ ε of ℓ(θ; x + δ, y)] (Madry et al. 2018), the inner maximum approximated by
    K-step projected gradient descent; clean = ½ is Goodfellow, Shlens and Szegedy's (2015) equal mix of the clean and
    adversarial loss. The warm-up grows ε linearly from 0. The robust loss is not convex in θ and training can settle on a
    network that calls every patch one class.

    Hand-derived: ε = 0 gives the same weights as convolution.cnn_fit with the same blocks, epochs, batch, lr and seed (its
    'last' network); with warmup = 2 and epochs = 3, 'eps' is [ε/2, ε, ε].
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    net = cv.cnn_init(blocks, X.shape[-1], None, seed)
    params, state, score = cv._params(net), {}, cnn_score(net)
    nb = int(np.ceil(len(X) / batch))
    losses, sizes, t = [], [], 0
    for _ in range(epochs):
        order, tot = rng.permutation(len(X)), 0.0
        for i in range(0, len(X), batch):
            idx = order[i:i + batch]
            Xb, yb = X[idx], y[idx]
            t += 1
            e = eps * min(1.0, t / (warmup * nb)) if warmup else eps
            if e > 0:
                A = pgd(score, Xb, yb, e, steps)[0]
                k = int(round(clean * len(idx)))
                A[:k] = Xb[:k]
                Xb = A
            out = cv.cnn_loss_grad(net, Xb, yb)
            g = out["grads"]
            adam_step(params, [gK for gK, tr in zip(g["K"], net["train"]) if tr] + list(g["c"]) + [g["w"], g["b"]], state, lr)
            tot += out["loss"] * len(idx)
        losses.append(tot / len(X))
        sizes.append(e)
    return {"net": net, "loss": np.array(losses), "eps": np.array(sizes)}
