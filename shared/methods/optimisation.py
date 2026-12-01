"""shared.methods.optimisation — batch, stochastic and mini-batch gradient descent, the noise of a mini-batch gradient,
the step-size limit set by curvature, and the loss floor a constant step size leaves (module 00, optimisation).

The objective is an average over patients, L(β) = (1/n) Σᵢ ℓᵢ(β). A variant is fixed by its batch size b: b = n is
batch gradient descent, b = 1 is stochastic gradient descent (SGD), anything between is mini-batch."""
from __future__ import annotations

import numpy as np

__all__ = ["minibatch_descent", "minibatch_gradient_noise", "stable_rate_limit", "constant_rate_floor"]


def minibatch_descent(grad, n: int, beta0, lr: float, batch_size: int, n_epochs: int, seed: int = 42) -> np.ndarray:
    """Gradient descent on an average over n patients, stepping on b patients at a time; returns the whole path.

    🗣️ Plain: instead of reading every patient's record before each adjustment, read a handful, adjust the weights a
    little in the direction that handful says, and move on to the next handful. One pass through every patient is an
    epoch. A handful of all n is batch gradient descent; a handful of one is stochastic gradient descent.
    💻 Developer: grad(idx, beta) must return the mean gradient over the rows idx. Each epoch shuffles 0…n−1 (seeded)
    and cuts it into consecutive batches of batch_size (the last may be smaller); for each batch,
    beta ← beta − lr · grad(batch, beta). ⌈n/b⌉ steps per epoch, each O(b·p) for a linear model, so O(n·p) per epoch
    whatever b is; path memory O(steps·p). Returns an array of shape (steps + 1, p), row 0 = beta0.
    🔬 Technical: β_{t+1} = β_t − η g_{B_t}(β_t), g_B = (1/|B|) Σ_{i∈B} ∇ℓᵢ. Each B_t is a uniformly random |B|-subset,
    so E g_{B_t} = ∇L (unbiased); batches within an epoch are drawn without replacement, so they are not independent.
    With b = n the update is deterministic. For constant η and b < n the iterates do not converge to a minimiser; they
    keep moving in a cloud near it whose spread grows roughly with η/b (see constant_rate_floor), and on a
    non-quadratic loss the cloud's centre can sit off the minimiser.

    Hand-derived: ℓᵢ(β) = (β − cᵢ)²/2 with c = [0, 2], so grad = β − mean(c[idx]). Batch (b = 2), lr = 0.5, β₀ = 4,
    2 epochs: 4 → 4 − 0.5·(4 − 1) = 2.5 → 2.5 − 0.5·1.5 = 1.75. SGD (b = 1), lr = 1: every step lands exactly on that
    patient's cᵢ, so each epoch visits 0 and 2 once each.
    """
    rng = np.random.default_rng(seed)
    beta = np.array(beta0, float)
    path = [beta.copy()]
    for _ in range(n_epochs):
        order = np.arange(n) if batch_size >= n else rng.permutation(n)
        for start in range(0, n, batch_size):
            beta = beta - lr * np.asarray(grad(order[start:start + batch_size], beta), float)
            path.append(beta.copy())
    return np.array(path)


def minibatch_gradient_noise(G, batch_size: int) -> float:
    """Expected squared distance between a random mini-batch's gradient and the full-data gradient.

    🗣️ Plain: how far, on average, the direction suggested by a handful of patients lies from the direction all of them
    together would suggest. Four times the patients per handful cuts it about four-fold; a handful of everyone has none.
    💻 Developer: G is the n×p table of per-patient gradients at one β; returns
    (1/b)·((n − b)/(n − 1))·mean ‖gᵢ − ḡ‖²; O(n·p).
    🔬 Technical: for B a uniformly random b-subset drawn without replacement, Cov(g_B) = (1/b)·((n − b)/(n − 1))·S
    with S = (1/n) Σᵢ (gᵢ − ḡ)(gᵢ − ḡ)ᵀ (the finite-population correction), so E‖g_B − ḡ‖² = tr Cov(g_B). At a
    minimiser ḡ = 0 and this is E‖g_B‖².

    Hand-derived: per-patient gradients [0], [3], [6] (n = 3, ḡ = 3), b = 2: the three pairs give 1.5, 3, 4.5, squared
    distances from 3 of 2.25, 0, 2.25, mean 1.5; formula (1/2)·(1/2)·((9 + 0 + 9)/3) = 1.5. With b = n it is 0.
    """
    G = np.asarray(G, float)
    G = G[:, None] if G.ndim == 1 else G
    n = len(G)
    spread = float(((G - G.mean(0)) ** 2).sum(1).mean())
    return spread * (n - batch_size) / (batch_size * (n - 1)) if n > 1 else 0.0


def stable_rate_limit(H) -> float:
    """The largest constant step size at which gradient descent can settle at a minimiser with Hessian H: 2/λ_max(H).

    🗣️ Plain: the longest stride that still lands closer to the bottom of the valley each time. A longer one overshoots
    by more than it gained, and the fit bounces from side to side instead of settling.
    💻 Developer: 2 / max(eigvalsh(H)); O(p³) for the eigenvalues of a p×p symmetric H.
    🔬 Technical: near a minimiser β̂, e_{t+1} ≈ (I − ηH) e_t, so each eigen-direction of H shrinks by |1 − ηλⱼ| per step:
    every direction with λⱼ > 0 contracts iff 0 < η < 2/λ_max; the slowest, |1 − ηλ_min|, sets the rate, so the steps needed grow
    with κ = λ_max/λ_min. For an L-smooth convex loss, η < 2/L is the global guarantee of descent, and L ≥ λ_max(H(β̂)).

    Hand-derived: H = diag(4, 1): λ_max = 4, limit 2/4 = 0.5.
    """
    return float(2 / np.linalg.eigvalsh(np.asarray(H, float)).max())


def constant_rate_floor(lr: float, noise: float) -> float:
    """Approximate excess loss at which stochastic gradient descent with a constant step size hovers above the minimum.

    🗣️ Plain: with a fixed stride and noisy directions, the fit never stops moving; it jitters around the best weights.
    The average extra error from that jitter is about a quarter of the stride times the noise in each step's direction.
    💻 Developer: lr · noise / 4, with noise = minibatch_gradient_noise(G at the minimiser, b); O(1).
    🔬 Technical: on a quadratic L = L* + ½ eᵀHe with gradient noise of covariance Σ_b, the stationary covariance C of
    e satisfies HC + CH − ηHCH = ηΣ_b. Taking the trace, E[L − L*] = ½ tr(HC) = (η/4)(tr Σ_b + tr(HCH)), so
    ≈ (η/4) tr Σ_b when ηλ_max ≪ 1. Assumes independent batches and a stationary walk; the loss must be near-quadratic
    over the jitter.

    Hand-derived: L = β²/2 (H = 1), noise variance 1, lr = 0.1: 0.1·1/4 = 0.025, against the exact stationary
    η/(2(2 − η)) = 0.1/3.8 = 0.0263.
    """
    return float(lr * noise / 4)
