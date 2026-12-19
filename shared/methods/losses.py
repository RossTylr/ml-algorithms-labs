"""shared.methods.losses — what a small network is charged for a mistake, and what that charge makes it learn (module 15,
Neural Network Foundations, 15.03.05): cross-entropy, focal loss (Lin et al. 2017) and hinge on one output, the triplet
loss (Schroff et al. 2015) on a list of output numbers, training under any of them, and the true chance that stands
behind a focal network's chance.

Conventions follow shared.methods.initialisation: X is patients × inputs, y is 0/1, hidden neurons are ReLU, and every
function trains or scores many networks side by side, one per start, which never share anything. X may be (starts,
patients, inputs) and y (starts, patients). A network is the dict of initialisation.deep_init; its output layer has one
neuron for cross-entropy, focal and hinge, and several for triplet.

Cost: one step of one network on a batch of m patients is O(m·Σ in·out), plus O(m³) for the triplets of the batch."""
from __future__ import annotations

import numpy as np

from .evaluation import auc_midrank
from .initialisation import deep_forward, deep_init

__all__ = ["point_loss", "focal_true_chance", "triplet_loss", "loss_grad", "loss_fit", "loss_score", "choose_step",
           "mix_nets", "net_distance", "loss_plane"]

SEED = 42
POINT = ("ce", "focal", "hinge")


def _stack(X, y=None):
    X = np.asarray(X, float)
    X = X[None] if X.ndim == 2 else X
    if y is None:
        return X
    y = np.asarray(y, float)
    return X, (y[None] if y.ndim == 1 else y)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def point_loss(z, y, loss: str = "ce", gamma: float = 2.0, weights=(1.0, 1.0)) -> tuple[np.ndarray, np.ndarray]:
    """What one patient is charged for the network's output z, and the push: the slope of that charge in z.

    🗣️ Plain: the network gives each patch a score, high for "lesion". The loss is the fine for a wrong or a hesitant
    score, and the push is how hard that patch pulls on the network to change its mind. Cross-entropy always pulls a
    little, even at patches already right; focal loss all but lets go of those; hinge lets go completely once a patch is
    right by a set margin.
    💻 Developer: u = (2y − 1)·z, q = 1 − σ(u). 'ce': softplus(−u), slope −q; 'focal': q^γ·softplus(−u), slope
    q^γ(γ·p·log p − q) with p = 1 − q; 'hinge': max(0, 1 − u), slope −1 where u < 1. Slopes are times (2y − 1); both are
    times weights[y] = (weight of a clear patch, weight of a lesion patch). Returns (charge, push), shaped like z. O(size).
    🔬 Technical: with p_t = σ(u): CE = −log p_t; FL = −(1 − p_t)^γ log p_t (Lin et al. 2017), equal to CE at γ = 0;
    hinge = [1 − u]₊ (Cortes and Vapnik 1995), subgradient 0 at the kink. CE and hinge are convex in z; FL with γ > 0 is
    not (at γ = 2 its slope peaks at 1.13 in size near p_t = 0.06 and returns to 1 as u → −∞). CE is a proper loss, FL and
    hinge are not (see focal_true_chance); all three are classification-calibrated.

    Hand-derived: a lesion (y = 1) at z = 0, so p_t = 0.5: CE 0.693147, push −0.5; focal γ = 2 0.25·0.693147 = 0.173287,
    push 0.25·(2·0.5·(−0.693147) − 0.5) = −0.298287; hinge 1, push −1. A clear patch at z = 2 has u = −2: hinge 3, push
    +1. A lesion at z = 2: hinge 0, push 0. Weights (1, 3) triple a lesion's charge and push and leave a clear patch's.
    """
    if loss not in POINT:
        raise ValueError(f"loss must be one of {POINT}, not {loss!r}")
    z, y = np.asarray(z, float), np.asarray(y, float)
    s = 2.0 * y - 1.0
    u, w = s * z, np.where(y > 0.5, weights[1], weights[0])
    if loss == "hinge":
        return w * np.maximum(0.0, 1.0 - u), w * -s * (u < 1.0)
    q, logp = _sigmoid(-u), -np.logaddexp(0.0, -u)
    if loss == "ce":
        return w * -logp, w * -s * q
    f = q ** gamma
    return w * -f * logp, w * s * f * (gamma * (1.0 - q) * logp - q)


def focal_true_chance(p, gamma: float = 2.0, weights=(1.0, 1.0)) -> np.ndarray:
    """The true chance of a lesion that stands behind a perfectly trained focal network's stated chance p.

    🗣️ Plain: a network trained with the focal loss hedges: it is fined little for being a bit unsure, so its stated
    chances huddle towards one half. If it says 0.30, the patches it says that about hold a lesion about 9 times in 100,
    not 30. This function undoes the hedge. It is exact only for a network that has learned all there is to learn.
    💻 Developer: q = 1 − p; a = w₁·q^γ(q − γ·p·log p), b = w₀·p^γ(p − γ·q·log q); return b/(a + b). weights = (w₀, w₁)
    as in point_loss. Increasing in p, so it moves no patch past another: AUC is unchanged. O(size).
    🔬 Technical: given the true chance η, the expected focal charge η·w₁·FL(p) + (1 − η)·w₀·FL(1 − p) is least where
    η·a = (1 − η)·b, the first-order condition in the logit, hence η = b/(a + b) (Charoenphakdee et al. 2021, for γ and
    equal weights). FL is therefore not a proper loss for γ > 0, but with equal weights p > ½ exactly when η > ½. With
    γ = 0 it is the prior-shift correction p·w₀/(p·w₀ + (1 − p)·w₁).

    Hand-derived: γ = 0 returns p. γ = 2, p = 0.3: a = 0.49·(0.7 + 0.6·1.203973) = 0.696968, b = 0.09·(0.3 +
    1.4·0.356675) = 0.071941, so 0.093562; p = 0.5 → 0.5; p = 0.7 → 0.906438. γ = 0 with weights (1, 4): p = 0.5 → 0.2.
    """
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    q = 1.0 - p
    a = weights[1] * q ** gamma * (q - gamma * p * np.log(p))
    b = weights[0] * p ** gamma * (p - gamma * q * np.log(q))
    return b / (a + b)


def triplet_loss(E, y, margin: float = 0.2) -> dict:
    """The triplet charge of a batch: every patient should sit nearer to the others with the same label than to any
    patient with the other label, by a margin.

    🗣️ Plain: the network gives each patch a place on a map instead of a chance. The loss takes three patches at a time:
    two of a kind and one of the other kind. If the two of a kind are not closer together than the odd one out, by a
    set margin, it pulls them together and pushes the odd one away. If they already are, it does nothing.
    💻 Developer: E (starts, m, k) are places; D = squared distances (starts, m, m). For every anchor a, positive p ≠ a
    of the same label, negative n of the other: t = D_ap − D_an + margin, charged [t]₊. The loss is the mean over the
    triplets with t > 0 (0 if there are none). Returns {'loss' (starts,), 'active' (starts,): the share of triplets with
    t > 0, 'grad' (starts, m, k)}. O(starts·m³).
    🔬 Technical: Schroff et al. (2015), with all triplets of the batch and the mean over non-zero terms (Hermans et al.
    2017, "batch all"). ∂L/∂E_i = 2·Σ_j (G_ij + G_ji)(E_i − E_j), where G = ∂L/∂D. All places equal is a stationary point
    with every triplet active and loss = margin: the collapsed map.

    Hand-derived: places 0 (lesion), 1 (lesion), 3 (clear) on a line, margin 0.2: the anchor 0 gives 1 − 9 + 0.2 < 0; the
    anchor 1 gives 1 − 4 + 0.2 < 0: loss 0, active 0, slope 0. Move the clear patch to 1.5: anchor 0 gives 1 − 2.25 +
    0.2 < 0, anchor 1 gives 1 − 0.25 + 0.2 = 0.95: loss 0.95, active 0.5, slopes −2, 3, −1 (they sum to 0).
    All three at the same place: loss 0.2, active 1, slope 0.
    """
    E, y = np.asarray(E, float), np.asarray(y)
    E = E[None] if E.ndim == 2 else E
    y = np.broadcast_to(y if y.ndim == 2 else y[None], E.shape[:2])
    m = E.shape[1]
    n2 = np.sum(E ** 2, axis=-1)
    D = np.maximum(n2[:, :, None] + n2[:, None, :] - 2.0 * np.matmul(E, np.swapaxes(E, -1, -2)), 0.0)
    same = (y[:, :, None] == y[:, None, :])
    valid = (same & ~np.eye(m, dtype=bool))[:, :, :, None] & ~same[:, :, None, :]   # anchor, positive, negative
    t = D[:, :, :, None] - D[:, :, None, :] + margin
    on = valid & (t > 0)
    count, total = on.sum(axis=(1, 2, 3)), valid.sum(axis=(1, 2, 3))
    k = np.maximum(count, 1)
    G = (on.sum(axis=3) - on.sum(axis=2)) / k[:, None, None]
    S = G + np.swapaxes(G, -1, -2)
    grad = 2.0 * (S.sum(axis=-1, keepdims=True) * E - np.matmul(S, E))
    return {"loss": np.where(on, t, 0.0).sum(axis=(1, 2, 3)) / k, "active": count / np.maximum(total, 1), "grad": grad}


def _output(net, f):
    return np.matmul(f["H"][-1], net["W"][-1]) + net["b"][-1]


def _unit(V):
    size = np.maximum(np.linalg.norm(V, axis=-1, keepdims=True), 1e-12)
    return V / size, size


def loss_grad(net, X, y, loss: str = "ce", gamma: float = 2.0, weights=(1.0, 1.0), margin: float = 0.2) -> dict:
    """The average loss of each network on its patients and its slope for every weight (back-propagation).

    🗣️ Plain: score every patch, work out each one's push, and pass those pushes back through the layers to the weights.
    Only this first step, the push at the output, changes from one loss to the next.
    💻 Developer: forward; δ = point_loss(...)[1]/n; for 'triplet' the outputs v are first scaled to places e = v/‖v‖
    and δ = (g − e(e·g))/‖v‖ with g = triplet_loss(e)['grad']; per layer, last to first: dW = Hᵀδ, db = Σδ,
    δ ← (δWᵀ)·1[Z > 0]. Returns {'loss' (starts,), 'out' (starts, patients, outputs), 'grads'
    {'W', 'b'}}. About twice the forward cost.
    🔬 Technical: ∇_W of (1/n)Σᵢ ℓ(f(xᵢ), yᵢ) depends on the loss only through ∂ℓ/∂f, so any loss with a (sub)gradient in
    the output trains any network. The ReLU kink is taken as 0. Unit-length places (Schroff et al. 2015) keep squared
    distances in [0, 4]; without it the slopes grow with the distances, and a large step can overflow.

    Hand-derived: no hidden layer, one input x = 1, W = 0, b = 0, a lesion: 'ce' loss 0.693147, dW = db = −0.5; 'focal'
    0.173287 and −0.298287; 'hinge' 1 and −1.
    """
    X, Y = _stack(X, y)
    f = deep_forward(net, X)
    out, n = _output(net, f), X.shape[-2]
    if loss == "triplet":
        out, size = _unit(out)
        t = triplet_loss(out, Y, margin)
        value, d = t["loss"], (t["grad"] - out * np.sum(t["grad"] * out, axis=-1, keepdims=True)) / size
    else:
        charge, push = point_loss(out[..., 0], Y, loss, gamma, weights)
        value, d = charge.mean(axis=-1), push[..., None] / n
    grads = {"W": [None] * len(net["W"]), "b": [None] * len(net["W"])}
    for i in reversed(range(len(net["W"]))):
        grads["W"][i] = np.matmul(np.swapaxes(f["H"][i], -1, -2), d)
        grads["b"][i] = d.sum(axis=-2, keepdims=True)
        if i:
            d = np.matmul(d, np.swapaxes(net["W"][i], -1, -2)) * (f["Z"][i - 1] > 0)
    return {"loss": value, "out": out, "grads": grads}


def loss_score(net, X, centres=None) -> np.ndarray:
    """One number per patient and network, higher for "more like a lesion".

    🗣️ Plain: with cross-entropy, focal or hinge it is the last neuron's score. With triplet there is no score, only a
    place on the map, so we ask which crowd the patch stands nearer to: past lesions or past clear patches.
    💻 Developer: centres None → the output neuron's value (the logit for 'ce' and 'focal'; σ of it is the chance);
    centres (c₀, c₁), each (starts, 1, k) → ‖e − c₀‖² − ‖e − c₁‖², with e the outputs scaled to length 1, as in
    training. Returns (networks, patients). Where X holds fewer patient groups than there are networks (loss_fit with
    starts > 1), each group is scored by its own networks in turn. O(n·Σ in·out).
    🔬 Technical: for the hinge the score is a signed margin with no probability attached; for triplet it is the
    nearest-class-mean rule in the learned map, linear in e.

    Hand-derived: one input, no hidden layer, W = [[2]], b = 1: x = 3 scores 7. W = [[1, 0]], b = 0 (two outputs): x = 3
    gives (3, 0), the place (1, 0); with centres (1, 0) for clear and (0, 1) for lesion it scores 0 − 2 = −2.
    """
    X, n = _stack(X), len(net["W"][0])
    if 1 < len(X) < n:                                                    # groups × starts networks, start by start
        s = n // len(X)
        cut = lambda a, j: [w[j::s] for w in a]
        parts = [loss_score({**net, "W": cut(net["W"], j), "b": cut(net["b"], j)}, X, centres and cut(centres, j)) for j in range(s)]
        return np.stack(parts, axis=1).reshape(n, -1)
    out = _output(net, deep_forward(net, X))
    if centres is None:
        return out[..., 0]
    out = _unit(out)[0]
    return np.sum((out - centres[0]) ** 2, axis=-1) - np.sum((out - centres[1]) ** 2, axis=-1)


def _centres(net, X, Y):
    out = _unit(_output(net, deep_forward(net, X)))[0]
    return tuple((np.where((Y == c)[..., None], out, 0.0).sum(axis=-2) / (Y == c).sum(axis=-1)[:, None])[:, None, :]
                 for c in (0, 1))


def loss_fit(X, y, hidden=(64, 64), loss: str = "ce", gamma: float = 2.0, weights=(1.0, 1.0), margin: float = 0.2,
             outputs: int = 8, lr: float = 0.01, momentum: float = 0.9, batch: int = 20, epochs: int = 30, starts: int = 1,
             net=None, masks=None, X_eval=None, every: int = 5, seed: int = SEED) -> dict:
    """Train networks under one loss by mini-batches with momentum, from a fresh start or from weights handed in.

    🗣️ Plain: show the network a handful of past patches at a time, work out the pushes under the chosen loss, and nudge
    every weight; one pass through all past patches is an *epoch*. Everything but the loss can be held the same, the first
    weights included, so that a difference between two networks is the loss's doing.
    💻 Developer: starts > 1 trains that many networks per group of patients, next to each other in the first axis.
    net = deep_init([d, *hidden, 1 or outputs], 'he') unless one is given (it is copied); per epoch shuffle, per batch g = loss_grad; v ← μv − lr·g, w ← w + v. 'triplet' draws each batch half lesion, half clear, with
    replacement, n/batch batches per epoch. masks (a list like net['W'], 0/1) keeps pruned weights at 0. Every `every`
    epochs, and at 0, records 'epoch', 'loss' (starts,) on the past patients and, with X_eval, 'score' (starts, patients).
    Returns {'net', 'centres' (triplet only), 'history'}. O(epochs·n·Σ in·out) per network.
    🔬 Technical: stochastic gradient descent with momentum (Polyak 1964) on a non-convex objective; no loss here comes
    with a guarantee of reaching its minimum. With the same seed, the first weights and the batch order are the same for
    'ce', 'focal' and 'hinge', so their runs are paired.

    Hand-derived: epochs 0 returns the He start of deep_init with the same seed; 'focal' with γ = 0 gives the weights of
    'ce' after any number of epochs; a weight masked to 0 is 0 at the end; separable patients are separated by every loss.
    """
    X, Y = _stack(X, y)
    if Y.shape[0] != X.shape[0]:
        Y = np.repeat(Y, X.shape[0], 0)
    if starts > 1:
        X, Y = np.repeat(X, starts, 0), np.repeat(Y, starts, 0)
    starts, n = X.shape[0], X.shape[1]
    net = deep_init([X.shape[-1], *hidden, outputs if loss == "triplet" else 1], "he", "relu", starts, seed) if net is None \
        else {**net, "W": [W.copy() for W in net["W"]], "b": [b.copy() for b in net["b"]]}
    masks = None if masks is None else [np.asarray(m, float) for m in masks]
    if masks is not None:
        net["W"] = [W * m for W, m in zip(net["W"], masks)]
    vel = {k: [np.zeros_like(a) for a in net[k]] for k in ("W", "b")}
    rng, rows = np.random.default_rng(seed + 1), np.arange(starts)[:, None]
    groups = [[np.flatnonzero(v == c) for v in Y] for c in (0, 1)] if loss == "triplet" else None
    Xe, hist = (_stack(X_eval) if X_eval is not None else None), {"epoch": [], "loss": [], "score": []}

    def record(epoch):
        c = _centres(net, X, Y) if loss == "triplet" else None
        hist["epoch"].append(epoch)
        if loss != "triplet":
            hist["loss"].append(point_loss(loss_score(net, X), Y, loss, gamma, weights)[0].mean(axis=-1))
        if Xe is not None:
            hist["score"].append(loss_score(net, Xe, c))
        return c

    centres = record(0)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            if loss == "triplet":
                h = batch // 2
                idx = np.stack([np.r_[rng.choice(groups[0][k], batch - h), rng.choice(groups[1][k], h)] for k in range(starts)])
                xb, yb = X[rows, idx], Y[rows, idx]
            else:
                xb, yb = X[:, order[s:s + batch]], Y[:, order[s:s + batch]]
            g = loss_grad(net, xb, yb, loss, gamma, weights, margin)["grads"]
            for k in ("W", "b"):
                for i, v in enumerate(vel[k]):
                    v *= momentum
                    v -= lr * (g[k][i] if masks is None or k == "b" else g[k][i] * masks[i])
                    net[k][i] += v
        if epoch % every == 0 or epoch == epochs:
            centres = record(epoch)
    return {"net": net, "centres": centres, "history": {k: np.array(v) for k, v in hist.items() if len(v)}}


def choose_step(X, y, X_held, y_held, steps, starts: int = 1, floor: float = 0.6, **fit) -> dict:
    """Train under one loss at several step sizes and keep the one that ranks held-out patients best.

    🗣️ Plain: how far to move the weights at each nudge is a choice, and each loss has its own best choice, because some
    push harder than others. To compare losses fairly, let each one try every step size and judge all of them by the same
    yardstick, on patients none of them was trained on.
    💻 Developer: for lr in steps: f = loss_fit(X, y, lr=lr, starts=starts, …); held[lr] = AUC on the held-out patients, one
    per network, with 0.5 where a score is not finite; step = the lr with the highest mean (the first of equals).
    Returns {'step', 'fit': the networks at that step, 'held': {lr: (networks,)}, 'failed': {lr: networks under floor}}.
    Cost: len(steps) trainings.
    🔬 Technical: a grid search on one hold-out set; the AUC is used because it is the same quantity for every loss and does
    not depend on where the line is drawn. The chosen step's held-out AUC is optimistic, so report a third set's.

    Hand-derived: steps (0, 0.05) on separable patients: step 0 leaves the He start, 0.05 separates them, so 'step' is
    0.05; a step of 1e200 overflows, which scores 0.5 and counts as failed.
    """
    held, fits = {}, {}
    Xh, Yh = _stack(X_held, y_held)
    for lr in steps:
        f = fits[lr] = loss_fit(X, y, lr=lr, starts=starts, **fit)
        s = loss_score(f["net"], Xh, f["centres"])
        held[lr] = np.array([auc_midrank(Yh[i // starts], v) if np.isfinite(v).all() else 0.5 for i, v in enumerate(s)])
    step = max(held, key=lambda r: held[r].mean())
    return {"step": step, "fit": fits[step], "held": held, "failed": {lr: int((v < floor).sum()) for lr, v in held.items()}}


def mix_nets(nets, shares) -> dict:
    """One network whose every weight is the stated mix of the same weight in several networks.

    🗣️ Plain: stand at one trained network and walk in a straight line to another. Half way there, every weight is half
    from the one and half from the other. This builds the network at any point of the walk.
    💻 Developer: W = Σ_j shares[j]·nets[j]['W'], layer by layer, the biases too; shares may be any numbers (a straight
    line uses 1 − t and t). Networks must share a shape. O(networks·weights).
    🔬 Technical: linear interpolation in weight space (Goodfellow et al. 2015; Frankle et al. 2020, "linear mode
    connectivity"). Reordering the neurons of a layer leaves a network's answers alone but moves it in weight space, so a
    ridge between two networks need not separate two different functions.

    Hand-derived: weights 2 and 6 mixed at shares 0.25 and 0.75 give 5; shares (1, 0) return the first network.
    """
    return {**nets[0], **{k: [sum(c * n[k][i] for c, n in zip(shares, nets)) for i in range(len(nets[0][k]))] for k in ("W", "b")}}


def net_distance(a, b) -> np.ndarray:
    """How far apart two networks of the same shape are: the straight-line distance between their weights, per start.

    🗣️ Plain: line the two networks' weights up one under the other, take the differences, square them, add them up and
    take the root: Pythagoras with as many sides as there are weights.
    💻 Developer: √(Σ over layers of Σ(a_W − b_W)² + Σ(a_b − b_b)²), shape (starts,). O(weights).
    🔬 Technical: the Euclidean norm of θ_a − θ_b; not invariant to reordering neurons or to the ReLU rescaling W_l → cW_l,
    W_{l+1} → W_{l+1}/c, so it measures how far training moved a network, not how differently two networks answer.

    Hand-derived: weights (3, 0) with bias 0 against (0, 4) with bias 0 → 5; a network against itself → 0.
    """
    return np.sqrt(sum(np.sum((x - z) ** 2, axis=(-2, -1)) for k in ("W", "b") for x, z in zip(a[k], b[k])))


def loss_plane(origin, along, aside, X, y, xs, ys, start: int = 0, loss: str = "ce", gamma: float = 2.0) -> dict:
    """A map of the loss on the flat sheet through three networks: height = average charge on the given patients.

    🗣️ Plain: a network has thousands of weights, so nobody can draw its landscape. But three networks lie on one flat
    sheet, as three points always do. Lay the sheet down, walk over it, and at every step note how badly the network
    with those weights does: valleys are good networks, ridges bad ones.
    💻 Developer: e₁ = (along − origin)/‖·‖; e₂ = the part of aside − origin at right angles to e₁, scaled to length 1;
    height[i, j] = mean point_loss at origin + xs[j]·e₁ + ys[i]·e₂. Returns {'height' (len(ys), len(xs)), 'along': x of
    `along`, 'aside': (x, y) of `aside`}. One network (index start). O(len(xs)·len(ys)·n·Σ in·out).
    🔬 Technical: a two-dimensional affine slice of the objective (Garipov et al. 2018 use the same plane). A slice can
    show a ridge between two minima that a path outside the slice goes round.

    Hand-derived: no hidden layer, one input x = 1, a lesion, weights (W, b) = (0, 0), (3, 0) and (1, 2): e₁ = (1, 0),
    e₂ = (0, 1), along at x = 3, aside at (1, 2); the height at (0, 0) is ln 2 = 0.693147 and at (3, 0) log(1 + e^−3) =
    0.048587.
    """
    pick = lambda n: {**n, "W": [w[start:start + 1] for w in n["W"]], "b": [w[start:start + 1] for w in n["b"]]}
    o, p, q = pick(origin), pick(along), pick(aside)
    flat = lambda n: np.concatenate([w.ravel() for w in n["W"] + n["b"]])
    d1, d2 = flat(p) - flat(o), flat(q) - flat(o)
    n1 = np.linalg.norm(d1)
    s = d2 @ d1 / n1
    n2 = np.linalg.norm(d2 - s * d1 / n1)
    height = np.empty((len(ys), len(xs)))
    for i, v in enumerate(ys):
        for j, h in enumerate(xs):
            cq = v / n2
            cp = (h - s * cq) / n1
            net = mix_nets([o, p, q], (1.0 - cp - cq, cp, cq))
            height[i, j] = point_loss(loss_score(net, X), np.asarray(y, float), loss, gamma)[0].mean()
    return {"height": height, "along": float(n1), "aside": (float(s), float(n2))}
