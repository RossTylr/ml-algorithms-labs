"""shared.methods.contrastive — contrastive and self-distilled representation learning (14.03.02, Deep
Semi-Supervised): SimCLR, MoCo and BYOL from scratch in NumPy, their losses with hand-written gradients, and the
discrete toy in which the InfoNCE score can be checked against the pointwise mutual information it should learn.

A network (the encoder) turns each unlabelled image patch into a short list of numbers, its representation h. It is
trained with no labels: two randomly altered copies of the same patch should land close together, and, for SimCLR
and MoCo, copies of different patches far apart. A small extra network (the projection head) sits on top of h during
this training and is then thrown away; a label is needed only afterwards, to fit a classifier on h (frozen) or to
train encoder and classifier together (fine-tuned).

Conventions. Patches (n, H, W) are flattened, centred on the pretraining patches' per-pixel mean and divided by their
overall standard deviation (stored as 'mean' and 'scale'). Layers are autoencoders' [W, b] lists, tanh between
layers and linear at the end of each block: encoder pixels → hidden → h, head h → hidden → z, BYOL's predictor
z → hidden → z. Alterations are semisupervised.augment_patches keyword dicts. Optimiser: autoencoders.adam_step.
"""
from __future__ import annotations

import copy

import numpy as np

from .autoencoders import _backward, _forward, _layers, adam_step
from .semisupervised import augment_patches, ridge_logistic

__all__ = ["info_nce", "nt_xent", "moco_loss", "byol_loss", "log_pmi", "sufficiency", "pmi_fit", "contrastive_init",
           "contrastive_fit", "contrastive_encode", "cosine_matrix", "finetune_fit", "finetune_predict"]

SEED = 42


def _unit(Z):
    n = np.linalg.norm(Z, axis=1, keepdims=True)
    return Z / n, n


def _unit_back(U, n, dU):
    """Gradient through u = z/‖z‖: (du − u(u·du))/‖z‖, row by row."""
    return (dU - U * np.sum(U * dU, 1, keepdims=True)) / n


def _softmax(S, axis=1):
    E = np.exp(S - S.max(axis, keepdims=True))
    return E / E.sum(axis, keepdims=True)


def info_nce(A, B, tau: float = 1.0, normalise: bool = False) -> dict:
    """The symmetric InfoNCE (CLIP) loss on a batch of n pairs (aᵢ, bᵢ), with its gradient.

    🗣️ Plain: line up n cards on the left and their n partners, shuffled, on the right. For each left card the score
    of every right card is turned into shares of 1 (a softmax), and the loss is how little share went to the true
    partner; then the same from the right side. A perfect matcher gives its partner nearly all the share.
    💻 Developer: S = A Bᵀ/τ (rows L2-normalised first if normalise); loss = mean_i −log softmax_row(S)ᵢᵢ + mean_j
    −log softmax_col(S)ⱼⱼ; G = (softmax_row − I)/n + (softmax_col − I)/n; dA = G B/τ, dB = Gᵀ A/τ (then back
    through the normalisation). Returns {"loss", "dA", "dB", "S", "top1" (share of rows whose largest score is the
    partner)}. O(n²·d) time, O(n²) memory.
    🔬 Technical: Oko et al. (2025) eq. (2) with in-batch negatives: R = E[−log e^{S(x₁,y₁)}/Σⱼ e^{S(x₁,yⱼ)}] +
    E[−log e^{S(x₁,y₁)}/Σⱼ e^{S(xⱼ,y₁)}], the sum of the two cross-entropies, not their mean. Over all scores, for
    every K ≥ 2 its minimisers are S = log P(x, y)/(P(x)P(y)) + const (their Lemma 1, after Oord et al. 2018), and
    2 log K − min R → 2·MI(x; y) as K → ∞.

    Hand-derived: A = B = I₂, τ = 1: S = I, each softmax gives its partner e/(e + 1) = 0.731059, so loss =
    2·(−ln 0.731059) = 0.626523 and top1 = 1; G = [[−0.268941, 0.268941], [0.268941, −0.268941]] = dA = dB.
    """
    A, B = np.asarray(A, float), np.asarray(B, float)
    if normalise:
        (UA, nA), (UB, nB) = _unit(A), _unit(B)
    else:
        UA, UB = A, B
    S = UA @ UB.T / tau
    n = len(S)
    Pr, Pc = _softmax(S, 1), _softmax(S, 0)
    d = np.arange(n)
    loss = float(-np.mean(np.log(Pr[d, d])) - np.mean(np.log(Pc[d, d])))
    G = (Pr - np.eye(n)) / n + (Pc - np.eye(n)) / n
    dUA, dUB = G @ UB / tau, G.T @ UA / tau
    if normalise:
        dUA, dUB = _unit_back(UA, nA, dUA), _unit_back(UB, nB, dUB)
    return {"loss": loss, "dA": dUA, "dB": dUB, "S": S, "top1": float(np.mean(S.argmax(1) == d))}


def nt_xent(Z1, Z2, tau: float = 0.5) -> dict:
    """SimCLR's loss (NT-Xent): 2B altered copies of B patches; each copy must pick out its partner from the other
    2B − 1 copies by cosine similarity.

    🗣️ Plain: two altered photos of each of B patches go in one pile. Pick any photo: among all the others, its twin
    should look the most alike. The loss is how little of the "most alike" share the twin got, averaged over every
    photo in the pile.
    💻 Developer: Z = [Z1; Z2] (2B × d); U = Z/‖Z‖ by row; S = U Uᵀ/τ with S_ii = −∞; pos(i) = (i + B) mod 2B;
    loss = mean_i −log softmax(S_i)_pos(i). G = (softmax(S) − onehot(pos))/2B; dU = (G + Gᵀ)U/τ; dZ through the
    normalisation. Returns {"loss", "dZ1", "dZ2", "S", "top1" (share of copies whose most similar other copy is the
    twin)}. O(B²·d) time, O(B²) memory.
    🔬 Technical: Chen et al. (2020), the normalised temperature-scaled cross-entropy: ℓᵢ = −log exp(sim(zᵢ,
    z_pos)/τ)/Σ_{k≠i} exp(sim(zᵢ, z_k)/τ), sim the cosine. Negatives are both copies of the other patches. Cosines lie
    in [−1, 1], so scores are bounded by 1/τ (Oko et al.'s Assumption 1 holds by construction).

    Hand-derived: Z1 = Z2 = I₂, τ = 1: copy 0 sees its twin at cosine 1 and the two others at 0, so its share is
    e/(e + 2) = 0.576117 and loss = −ln 0.576117 = 0.551445 (every copy alike); top1 = 1.
    """
    Z = np.vstack([np.asarray(Z1, float), np.asarray(Z2, float)])
    N, B = len(Z), len(Z1)
    U, nZ = _unit(Z)
    S = U @ U.T / tau
    np.fill_diagonal(S, -np.inf)
    P = _softmax(S, 1)
    pos = (np.arange(N) + B) % N
    loss = float(np.mean(-np.log(P[np.arange(N), pos])))
    G = P.copy()
    G[np.arange(N), pos] -= 1
    G /= N
    dZ = _unit_back(U, nZ, (G + G.T) @ U / tau)
    return {"loss": loss, "dZ1": dZ[:B], "dZ2": dZ[B:], "S": S, "top1": float(np.mean(S.argmax(1) == pos))}


def moco_loss(q, k, queue, tau: float = 0.2) -> dict:
    """MoCo's loss: a query copy must pick out its key (the other copy, encoded by a slowly moving twin network)
    from a queue of keys kept from earlier batches.

    🗣️ Plain: the trainee sees one photo and must find its twin in a line-up: the twin plus a long queue of photos of
    other patches remembered from earlier rounds. The line-up photos were described by a slower-learning copy of the
    trainee, so earlier and later descriptions stay comparable.
    💻 Developer: q̂ = q/‖q‖, k̂ = k/‖k‖; logits = [q̂·k̂, q̂ Qᵀ]/τ (Q, K × d, rows of unit length); loss = mean
    −log softmax(logits)₀; dq through the normalisation (no gradient to k or Q). Returns {"loss", "dq", "top1"}.
    O(B·K·d).
    🔬 Technical: He et al. (2020): InfoNCE with K negatives from a FIFO queue of keys from the momentum encoder
    θ_k ← m·θ_k + (1 − m)·θ_q. The queue decouples the number of negatives from the batch size; its keys come from
    slightly older encoders, which the momentum keeps close.

    Hand-derived: q = k = [[1, 0]], queue [[0, 1], [−1, 0]], τ = 1: logits [1, 0, −1], share of the key
    e/(e + 1 + e⁻¹) = 0.665241, loss = 0.407606, top1 = 1.
    """
    Uq, nq = _unit(np.asarray(q, float))
    Uk, _ = _unit(np.asarray(k, float))
    Q = np.asarray(queue, float)
    L = np.column_stack([np.sum(Uq * Uk, 1), Uq @ Q.T]) / tau
    P = _softmax(L, 1)
    G = P.copy()
    G[:, 0] -= 1
    G /= len(L)
    dUq = (G[:, :1] * Uk + G[:, 1:] @ Q) / tau
    return {"loss": float(np.mean(-np.log(P[:, 0]))), "dq": _unit_back(Uq, nq, dUq),
            "top1": float(np.mean(L.argmax(1) == 0))}


def byol_loss(p, z) -> dict:
    """BYOL's loss: the online network's prediction for one copy should point the same way as the target network's
    output for the other copy. No other patches are involved.

    🗣️ Plain: the trainee describes one photo and tries to guess how a slower-moving copy of itself described the
    twin photo. There is no line-up of other patches, so nothing directly stops every description becoming the same;
    the slow copy and the extra guessing layer (the predictor) are what keep that from happening in practice.
    💻 Developer: loss = mean_i (2 − 2 p̂ᵢ·ẑᵢ), p̂ and ẑ the rows normalised; dp = through the normalisation of
    −2ẑ/B; no gradient to z (the target). Returns {"loss", "dp"}. O(B·d).
    🔬 Technical: Grill et al. (2020): ‖p̂ − ẑ‖² = 2 − 2 cos(p, z), symmetrised over the two copies by the caller;
    the target is an exponential moving average of the online encoder and head. A constant representation minimises
    the loss, so non-collapse is a property of the training dynamics (predictor, moving average), not of the
    objective.

    Hand-derived: p = [[1, 0]], z = [[0, 2]]: cosine 0, loss 2. p = [[1, 1]], z = [[1, 0]]: cosine 0.707107, loss
    2 − 1.414214 = 0.585786.
    """
    Up, npn = _unit(np.asarray(p, float))
    Uz, _ = _unit(np.asarray(z, float))
    return {"loss": float(np.mean(2 - 2 * np.sum(Up * Uz, 1))), "dp": _unit_back(Up, npn, -2 * Uz / len(Up))}


def log_pmi(P) -> np.ndarray:
    """The pointwise mutual information of every pair in a joint table: log P(x, y)/(P(x)P(y)).

    🗣️ Plain: how much more often two things turn up together than they would by chance, on a log scale: 0 means
    no more than chance, positive means together more often, negative less often.
    💻 Developer: P (nx × ny), a probability table: entries > 0, summing to 1. Returns log P − log P(x) −
    log P(y), the margins taken from P. O(nx·ny).
    🔬 Technical: PMI(x, y) = log p(x, y)/(p(x)p(y)); its P-weighted mean is the mutual information. It is the
    minimiser of the InfoNCE risk up to a constant (Oko et al. 2025, Lemma 1); bounded only when every P(x, y) > 0.

    Hand-derived: P = [[0.4, 0.1], [0.1, 0.4]]: margins ½, ratios 1.6 and 0.4, so log PMI = [[0.470004,
    −0.916291], [−0.916291, 0.470004]]; centred on its mean (−0.223144) it is ±ln 2 = ±0.693147.
    """
    P = np.asarray(P, float)
    return np.log(P) - np.log(P.sum(1, keepdims=True)) - np.log(P.sum(0, keepdims=True))


def sufficiency(P, S) -> float:
    """How much a pair score S loses about each view given the other: Oko et al.'s Suff(S), the sum of two expected
    Kullback–Leibler divergences between the true conditionals and those S implies.

    🗣️ Plain: if you used only the score to guess one copy from the other, how far would your guesses be from the
    truth, in units of information (nats)? 0 means the score has kept everything the two copies share; a score that
    ignores the pair entirely loses twice the information they share.
    💻 Developer: Q ∝ e^S · P(x)P(y); returns E_x KL(P(y|x) ‖ Q(y|x)) + E_y KL(P(x|y) ‖ Q(x|y)). O(nx·ny).
    🔬 Technical: Definition 1 of Oko et al. (2025); P̂_S(x, y) ∝ e^{S(x,y)} P(x)P(y). Suff(S) = 0 iff S = log PMI
    + const; Suff(0) = 2·MI(x; y). Proposition 1: Suff(S) equals the K → ∞ InfoNCE excess risk and is at most the
    K-sample excess risk times (1 + C/K) under bounded scores.

    Hand-derived: P = [[0.4, 0.1], [0.1, 0.4]]: Suff(log PMI) = 0; Suff(0) = 2·(0.8·ln 1.6 + 0.2·ln 0.4) =
    2·0.192745 = 0.385490.
    """
    P, S = np.asarray(P, float), np.asarray(S, float)
    px, py = P.sum(1), P.sum(0)
    Q = np.exp(S - S.max()) * px[:, None] * py[None, :]
    Qyx, Qxy = Q / Q.sum(1, keepdims=True), Q / Q.sum(0, keepdims=True)
    Pyx, Pxy = P / px[:, None], P / py[None, :]
    return float(np.sum(P * (np.log(Pyx) - np.log(Qyx))) + np.sum(P * (np.log(Pxy) - np.log(Qxy))))


def pmi_fit(P, dim: int, steps: int = 3000, batch: int = 256, lr: float = 0.05, seed: int = SEED) -> dict:
    """InfoNCE on a discrete toy: pairs drawn from a known joint table, each value of x and of y given its own
    dim-number embedding, and the pair score S(x, y) = u_x·v_y learnt with info_nce.

    🗣️ Plain: a toy where the right answer is known. Two copies are described by a few categories each; the method
    sees only pairs of copies drawn from the table, and learns a score for every pair. The theory says the best
    score is the log of "how much more often than chance" (log PMI), if the embeddings have room for it.
    💻 Developer: U (nx × dim), V (ny × dim) ~ N(0, 0.1²); each step draws batch pairs (i, j) ~ P, takes info_nce
    (U[i], V[j]) (τ = 1, no normalisation), scatters dA, dB back onto the rows, and takes an Adam step with step size
    lr·(1 − t/steps). Returns {"U", "V", "S" = U Vᵀ, "loss" per step}. O(steps·batch²·dim).
    🔬 Technical: stochastic minimisation of Oko et al.'s eq. (2) over rank-dim bilinear scores, with in-batch
    negatives (independent of the anchor, so their Lemma 1 applies). When dim ≥ the rank of the centred log PMI the
    minimiser is log PMI + const; below it the score must drop structure, and which structure is decided by the KL
    objective, close to but not the same as truncating the SVD of log PMI. Non-convex in (U, V); the linear decay
    takes the step to 0 so that the stochastic iterates settle.

    Hand-derived: P = [[0.4, 0.1], [0.1, 0.4]], dim = 1: the centred learnt S approaches the centred log PMI,
    ±ln 2 = ±0.693147, and Suff(S) approaches 0.
    """
    P = np.asarray(P, float)
    rng = np.random.default_rng(seed)
    nx, ny = P.shape
    U, V = rng.normal(0, 0.1, (nx, dim)), rng.normal(0, 0.1, (ny, dim))
    params, state, flat, hist = [U, V], {}, P.ravel() / P.sum(), []
    for t in range(steps):
        ij = rng.choice(nx * ny, batch, p=flat)
        i, j = ij // ny, ij % ny
        r = info_nce(U[i], V[j])
        gU, gV = np.zeros_like(U), np.zeros_like(V)
        np.add.at(gU, i, r["dA"])
        np.add.at(gV, j, r["dB"])
        adam_step(params, [gU, gV], state, lr * (1 - t / steps))
        hist.append(r["loss"])
    return {"U": U, "V": V, "S": U @ V.T, "loss": np.array(hist)}


def contrastive_init(size: int = 256, hidden: int = 64, dim: int = 32, proj: int = 16, method: str = "simclr",
                     seed: int = SEED) -> dict:
    """A fresh, untrained encoder and projection head (and, for BYOL, a predictor).

    🗣️ Plain: before any learning, set up the network that turns a patch into dim numbers (the encoder) and the
    small extra network used only while learning (the head). Its weights are random, so its numbers mean nothing yet.
    💻 Developer: {"method", "enc": [size → hidden → dim], "head": [dim → hidden → proj], "pred" (BYOL only):
    [proj → hidden → proj]}; each a list of [W, b], W ~ N(0, 1/fan-in), b = 0, from default_rng(seed).
    🔬 Technical: LeCun-normal starts (autoencoders._layers); tanh within a block, linear at its end. SimCLR
    showed that the representation before the head transfers better than the head's output (Chen et al. 2020).

    Hand-derived: size 4, hidden 3, dim 2, proj 2: enc shapes (4, 3), (3, 2); head (2, 3), (3, 2); BYOL adds pred
    (2, 3), (3, 2); the same seed gives the same weights.
    """
    rng = np.random.default_rng(seed)
    m = {"method": method, "enc": _layers([size, hidden, dim], rng), "head": _layers([dim, hidden, proj], rng)}
    if method == "byol":
        m["pred"] = _layers([proj, hidden, proj], rng)
    return m


def _std(m, X):
    F = np.asarray(X, float).reshape(len(X), -1)
    return (F - m["mean"]) / m["scale"]


def _fwd(blocks, H):
    acts = []
    for L in blocks:
        a = _forward(L, H)
        acts.append(a)
        H = a[-1]
    return acts, H


def _bwd(blocks, acts, dH):
    grads = []
    for L, a in zip(reversed(blocks), reversed(acts)):
        g, dH = _backward(L, a, dH)
        grads = g + grads
    return [x for g in grads for x in g]


def _params(blocks):
    return [x for L in blocks for layer in L for x in layer]


def contrastive_fit(X, method: str = "simclr", steps: int = 2000, batch: int = 128, tau: float = 0.5,
                    lr: float = 1e-3, aug=None, hidden: int = 64, dim: int = 32, proj: int = 16,
                    momentum: float = 0.99, queue: int = 1024, seed: int = SEED) -> dict:
    """Train an encoder on unlabelled patches by SimCLR, MoCo or BYOL.

    🗣️ Plain: show the network two randomly altered copies of each patch in a batch. SimCLR: each copy must find its
    twin among all the batch's copies. MoCo: the same, but the line-up is a long queue of earlier patches described
    by a slower-moving copy of the network. BYOL: each copy's description must predict the slower copy's description
    of its twin, with no line-up at all. No label is used: whatever the two copies share is what gets learnt.
    💻 Developer: m = contrastive_init(...); 'mean', 'scale' from X. Each step: B = batch patches without
    replacement; V1, V2 = two augment_patches(**aug) copies, standardised.
      simclr: z = head(enc(V)); nt_xent(z1, z2, tau); gradient through both copies.
      moco:   q = online(V1), k = target(V2); moco_loss(q, k, queue, tau); then push k̂ into the queue (FIFO, length
              queue; starts as random unit vectors); target ← momentum·target + (1 − momentum)·online.
      byol:   p = pred(online(V)), t = target(V); byol_loss(p1, t2) + byol_loss(p2, t1); same moving average.
    Adam (lr). One generator, default_rng(seed + 1), draws batches and alterations. Returns m with "hist": per-step
    "loss", "top1" (NaN for BYOL) and "spread" (mean over dimensions of the SD of the normalised head outputs; near
    0 means every patch got the same output, collapse). O(steps·B·(pixels·hidden)), plus O(B²) (SimCLR) or O(B·queue)
    (MoCo) for the loss.
    🔬 Technical: Chen et al. (2020) SimCLR, He et al. (2020) MoCo (one-sided, as v1/v2), Grill et al. (2020) BYOL
    (symmetrised). Departures, all fixed here: a dense two-layer encoder on 16 × 16 patches, not a ResNet; turns,
    shifts and noise instead of crops and colour distortion; Adam without weight decay or LARS; queue 1,024 (MoCo
    65,536); momentum 0.99 fixed (MoCo 0.999, BYOL 0.996 rising to 1). The objectives are non-convex; no convergence
    is claimed. What the representation keeps is whatever the two copies share, so the alterations, not the method,
    decide it (Tian et al. 2020).

    Hand-derived: steps = 0 returns contrastive_init(..., seed) with 'mean' = the per-pixel mean of X and 'scale' its
    overall SD, and empty histories; the same seed gives the same network twice.
    """
    X = np.asarray(X, float)
    aug = aug or {}
    m = contrastive_init(X[0].size, hidden, dim, proj, method, seed)
    F = X.reshape(len(X), -1)
    m["mean"], m["scale"] = F.mean(0), F.std()
    rng = np.random.default_rng(seed + 1)
    online = [m["enc"], m["head"]] + ([m["pred"]] if method == "byol" else [])
    params, state = _params(online), {}
    if method in ("moco", "byol"):
        m["target"] = copy.deepcopy([m["enc"], m["head"]])
    if method == "moco":
        m["queue"] = _unit(rng.normal(size=(queue, proj)))[0]
    hist = {"loss": [], "top1": [], "spread": []}
    for _ in range(steps):
        idx = rng.choice(len(X), batch, replace=False)
        V1 = _std(m, augment_patches(X[idx], rng, **aug)["X"])
        V2 = _std(m, augment_patches(X[idx], rng, **aug)["X"])
        if method == "simclr":
            a1, z1 = _fwd(online, V1)
            a2, z2 = _fwd(online, V2)
            r = nt_xent(z1, z2, tau)
            grads = [x + y for x, y in zip(_bwd(online, a1, r["dZ1"]), _bwd(online, a2, r["dZ2"]))]
            loss, top1, out = r["loss"], r["top1"], z1
        elif method == "moco":
            a1, q = _fwd(online, V1)
            k = _fwd(m["target"], V2)[1]
            r = moco_loss(q, k, m["queue"], tau)
            grads = _bwd(online, a1, r["dq"])
            m["queue"] = np.vstack([_unit(k)[0], m["queue"]])[:queue]
            loss, top1, out = r["loss"], r["top1"], q
        else:
            a1, p1 = _fwd(online, V1)
            a2, p2 = _fwd(online, V2)
            r1, r2 = byol_loss(p1, _fwd(m["target"], V2)[1]), byol_loss(p2, _fwd(m["target"], V1)[1])
            grads = [x + y for x, y in zip(_bwd(online, a1, r1["dp"]), _bwd(online, a2, r2["dp"]))]
            loss, top1, out = r1["loss"] + r2["loss"], np.nan, a1[1][-1]
        adam_step(params, grads, state, lr)
        if method in ("moco", "byol"):
            for at, ao in zip(_params(m["target"]), _params([m["enc"], m["head"]])):
                at *= momentum
                at += (1 - momentum) * ao
        hist["loss"].append(loss)
        hist["top1"].append(top1)
        hist["spread"].append(float(_unit(out)[0].std(0).mean()))
    m["hist"] = {k: np.array(v, float) for k, v in hist.items()}
    return m


def contrastive_encode(m, X) -> np.ndarray:
    """The representation h of each patch: the encoder's output, before the projection head.

    🗣️ Plain: the dim numbers the trained network gives a patch; a classifier is then fitted to these numbers
    instead of the 256 pixels.
    💻 Developer: h = enc((flatten(X) − mean)/scale): tanh hidden layer, linear output. (n, dim). O(n·pixels·hidden).
    🔬 Technical: f(x) of Chen et al. (2020); the head g is discarded after pretraining.

    Hand-derived: for an untrained m (steps = 0), h equals tanh(x̃W₁ + b₁)W₂ + b₂ with x̃ the standardised pixels.
    """
    return _forward(m["enc"], _std(m, X))[-1]


def cosine_matrix(H1, H2) -> np.ndarray:
    """Cosine similarity of every row of H1 with every row of H2.

    🗣️ Plain: how closely two lists of numbers point the same way, from 1 (same direction) through 0 (unrelated) to
    −1 (opposite), whatever their lengths.
    💻 Developer: (H1/‖H1‖)(H2/‖H2‖)ᵀ, rows normalised; (n1, n2). O(n1·n2·d).
    🔬 Technical: cos(a, b) = a·b/(‖a‖‖b‖), the similarity SimCLR, MoCo and BYOL all train on (after the head).

    Hand-derived: H1 = [[1, 0]], H2 = [[1, 1], [0, 2]] → [[0.707107, 0]].
    """
    return _unit(np.asarray(H1, float))[0] @ _unit(np.asarray(H2, float))[0].T


def finetune_fit(m, X, y, steps: int = 1000, lr: float = 1e-3, aug=None, l2: float = 1.0, freeze: bool = False,
                 seed: int = SEED) -> dict:
    """A lesion classifier on top of an encoder: a logistic output on h, started at the penalised logistic regression
    on h of the labelled patches, then trained on altered copies with the encoder held fixed (frozen) or trained too
    (fine-tuned).

    🗣️ Plain: first fit a simple risk score to the encoder's numbers for the few labelled patches. Then keep
    practising on altered copies of those patches: frozen, only the score's weights move; fine-tuned, the encoder's
    weights move as well, so the numbers themselves can change to suit the labels, for better or worse.
    💻 Developer: β = ridge_logistic(contrastive_encode(m, X), y, l2); net = {copy of enc, out = [β₁…, β₀]}. Each
    step: V = augment_patches(X, **aug) (every labelled patch), p = σ(out(enc(V))), log-loss gradient, Adam (lr) on
    out only (freeze) or on enc and out. default_rng(seed + 3). Returns net. O(steps·n·pixels·hidden).
    🔬 Technical: linear probing then fine-tuning (LP-FT, Kumar et al. 2022): starting the head at the probe's
    solution keeps early gradients from a random head from distorting the features. The penalty l2 applies only to the
    starting β; the steps that follow are unpenalised, so on separable labels the weights grow. Frozen and fine-tuned
    runs share the start, the copies and the step sizes, and differ only in whether the encoder's weights move. An
    untrained m gives the from-scratch network trained the same way.

    Hand-derived: steps = 0 returns out = ridge_logistic(h, y, l2) (slopes, then intercept) and the encoder
    unchanged; with freeze = True the encoder is unchanged after any number of steps.
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    aug = aug or {}
    net = {"enc": copy.deepcopy(m["enc"]), "mean": m["mean"], "scale": m["scale"]}
    beta = ridge_logistic(contrastive_encode(m, X), y, l2)
    net["out"] = [[beta[1:, None].copy(), beta[:1].copy()]]
    rng = np.random.default_rng(seed + 3)
    blocks = [net["enc"], net["out"]]
    params, state = _params(blocks), {}
    for _ in range(steps):
        acts, z = _fwd(blocks, _std(net, augment_patches(X, rng, **aug)["X"]))
        p = 0.5 * (1 + np.tanh(z[:, 0] / 2))
        g = _bwd(blocks, acts, ((p - y) / len(y))[:, None])
        adam_step(params[-2:] if freeze else params, g[-2:] if freeze else g, state, lr)
    return net


def finetune_predict(net, X) -> np.ndarray:
    """The classifier's score in (0, 1) for each patch; read as lesion above 0.5.

    🗣️ Plain: the trained network's score for each new patch, near 1 for "lesion" and near 0 for "clear". It is a
    score, not a calibrated chance.
    💻 Developer: σ(out(enc((flatten(X) − mean)/scale))). (n,). O(n·pixels·hidden).
    🔬 Technical: the logistic output of finetune_fit; trained on a handful of labels without a calibration step.

    Hand-derived: for net = finetune_fit(m, X, y, steps=0), the score equals σ(β₀ + contrastive_encode(m, X)·β₁…).
    """
    z = _fwd([net["enc"], net["out"]], _std(net, X))[1]
    return 0.5 * (1 + np.tanh(z[:, 0] / 2))
