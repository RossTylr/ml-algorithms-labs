"""shared.methods.federated — federated averaging and differentially private training of a logistic risk model, from
scratch in NumPy (module 31, 31.05.01).

Several sites each hold their own patients and never send a record. Each round the server sends one set of weights; every
site takes a few gradient steps on its own patients (`local_train`, built on `site_gradient`) and sends back only its new
weights; the server averages them, each site counted by its number of patients (`fedavg`). Differential privacy is added at
the site: every patient's gradient is cut to length at most C (`clip_rows`) and Gaussian noise of standard deviation σC is
added to the site's summed gradient at every step, so what leaves the site says little about any one patient.
`zcdp_epsilon` and `noise_multiplier` convert between σ, the number of noisy steps and the privacy budget (ε, δ).
`ridge_logistic` is the exact minimiser every arm is measured against.

Conventions. X is (n, d) without an intercept column; weights w are (d + 1,), intercept first, as in
`classification.logistic_predict_proba`. The loss is the mean log loss plus (l2/2)·‖slopes‖², the intercept unpenalised.
Neighbouring datasets differ by adding or removing one patient at one site (sensitivity C of a site's clipped sum), or, when
site sizes are public, by replacing one patient's record with another (sensitivity 2C): pass `sensitivity=2` to the accounting."""
from __future__ import annotations

import numpy as np

from .classification import sigmoid

__all__ = ["clip_rows", "site_gradient", "local_train", "fedavg", "ridge_logistic", "zcdp_epsilon", "noise_multiplier"]


def _A(X) -> np.ndarray:
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    return np.column_stack([np.ones(len(X)), X])


def clip_rows(G, C: float) -> np.ndarray:
    """Shorten every row whose length exceeds C to length C, keeping its direction; shorter rows are left as they are.

    🗣️ Plain: each patient's gradient is that patient's push on the weights. Clipping caps how hard any one patient may push:
    a push longer than C is shrunk to C, pointing the same way. Then no single patient, however unusual, can move the model by
    more than a known amount, which is what lets the noise added afterwards hide them.
    💻 Developer: G (n, k); norms ‖G_i‖₂; scale min(1, C/‖G_i‖) per row (0-length rows unchanged). O(n·k) time and memory.
    🔬 Technical: clip_C(g) = g · min(1, C/‖g‖₂), the Euclidean projection onto the ball of radius C; the sum Σ_i clip_C(g_i)
    then has L2 sensitivity C to adding or removing one row, and 2C to replacing one row with another.

    Hand-derived: rows [3, 4] (length 5) and [0.3, 0.4] (length 0.5) at C = 1 → [0.6, 0.8] and [0.3, 0.4].
    """
    G = np.asarray(G, float)
    if C <= 0:
        raise ValueError("C must be positive")
    norm = np.linalg.norm(G, axis=1, keepdims=True)
    return G * np.minimum(1.0, C / np.where(norm > 0, norm, 1.0))


def site_gradient(w, X, y, l2: float = 0.0, clip: float | None = None, sigma: float = 0.0, rng=None) -> np.ndarray:
    """The mean gradient of one site's loss, optionally with each patient's gradient clipped and Gaussian noise added.

    🗣️ Plain: each patient pushes the weights in proportion to how wrong their predicted risk is (risk minus outcome). The site
    adds up the pushes and divides by its number of patients. For privacy it first caps every push at C, then adds random noise
    of size σ × C to the total before dividing: one patient's push is then lost in the noise, and a small site, dividing by
    fewer patients, ends up with noisier steps than a large one.
    💻 Developer: A = [1 | X]; G = (σ(Aw) − y)·A (n, d + 1); if clip: G = clip_rows(G, clip); s = G.sum(0) + N(0, (σ·clip)²
    I) if sigma > 0 (clip required); return s/n + l2·[0, w₁…]. O(n·d) time and memory.
    🔬 Technical: ĝ = (1/n)(Σ_i clip_C(∇ℓ_i(w)) + ξ) + λ w̃, ξ ~ N(0, σ²C² I), w̃ the slopes; the Gaussian mechanism on a sum of
    L2 sensitivity C (add or remove one patient), so one call is (σ⁻²/2)-zCDP (Bun and Steinke 2016); with n public, neighbours
    replace one patient, sensitivity 2C, and one call is (2σ⁻²)-zCDP. Without clip and noise, ∇ of the mean log loss plus
    (λ/2)‖w̃‖².

    Hand-derived: x = [0, 1], y = [0, 1], w = [0, 0]: rows 0.5·[1, 0] and −0.5·[1, 1]; mean [0, −0.25]; at clip 0.5 the second
    row (length 0.7071) becomes [−0.3536, −0.3536], mean [0.0732, −0.1768]; l2 = 1 at w = [0, 2] adds [0, 2].
    """
    A, y, w = _A(X), np.asarray(y, float), np.asarray(w, float)
    G = (sigmoid(A @ w) - y)[:, None] * A
    if clip is not None:
        G = clip_rows(G, clip)
    s = G.sum(0)
    if sigma > 0:
        if clip is None:
            raise ValueError("noise needs a clip: without one a patient's gradient has no bound")
        s = s + (rng if rng is not None else np.random.default_rng()).normal(0.0, sigma * clip, s.shape)
    return s / len(y) + l2 * np.r_[0.0, w[1:]]


def local_train(w, X, y, steps: int, lr: float, l2: float = 0.0, clip: float | None = None, sigma: float = 0.0,
                rng=None) -> np.ndarray:
    """A site's turn in a round: `steps` gradient-descent steps on its own patients from the weights the server sent.

    🗣️ Plain: the site starts from the shared model, nudges it a few times towards what fits its own patients best, and returns
    the nudged weights. Only weights leave the site, never a record.
    💻 Developer: repeat steps times: w ← w − lr · site_gradient(w, X, y, l2, clip, sigma, rng). Returns a new array.
    O(steps·n·d) time, O(n·d) memory.
    🔬 Technical: full-batch (noisy) gradient descent on F_k(w) = mean_i ℓ_i(w) + (λ/2)‖w̃‖²; with noise, each step is one use
    of the Gaussian mechanism, so a site's privacy loss composes over every step it takes in every round.

    Hand-derived: x = [0, 1], y = [0, 1], w = [0, 0], lr 1: step 1 → [0, 0.25]; step 2: risks 0.5 and σ(0.25) = 0.5622, mean
    gradient [0.5·0.5 + 0.5·(0.5622 − 1), 0.5·(0.5622 − 1)] = [0.0311, −0.2189] → [−0.0311, 0.4689].
    """
    w = np.array(w, float)
    for _ in range(int(steps)):
        w = w - lr * site_gradient(w, X, y, l2, clip, sigma, rng)
    return w


def fedavg(sites, rounds: int, steps: int, lr: float, l2: float = 0.0, clip: float | None = None, sigma: float = 0.0,
           rng=None, w0=None, history: bool = False):
    """Federated averaging: each round every site trains locally from the shared weights; the server averages the results.

    🗣️ Plain: like a shared protocol revised by post. The centre posts the current version to each site; each site tries it on
    its own patients and posts back an amended copy; the centre blends the copies, a site with twice the patients counting twice
    as much, and posts the blend. Records stay where they are. With one step per round this gives exactly the model one would
    get by pooling every record; with several steps per round, sites whose patients differ pull their copies apart, and the
    blend can settle somewhere pooling would not.
    💻 Developer: sites = [(X_k, y_k), …]; w = w0 or zeros; per round: w_k = local_train(w, X_k, y_k, steps, lr, l2, clip,
    sigma, rng) for each k; w = Σ n_k w_k / Σ n_k. Returns w, or (w, (rounds + 1, d + 1) weights after each round, start
    first) if history. O(rounds·steps·N·d) time for N patients in all; messages: 2·K·rounds vectors of d + 1 numbers.
    🔬 Technical: McMahan et al. (2017) FedAvg with full local batches. With steps = 1 it is gradient descent on
    F(w) = Σ_k (n_k/N) F_k(w), the pooled objective. With steps > 1 and heterogeneous F_k its fixed point generally differs
    from argmin F (Charles and Konečný 2021; Wang et al. 2020 call it objective inconsistency); with noise σ, every site's local steps are
    (Δ²/(2σ²))-zCDP each (Δ = 1 add or remove, 2 replace one, in units of C), rounds·steps of them in all.

    Hand-derived: sites ([0], [0]) and ([1], [1]), lr 1, one round of one step from 0: site gradients [0.5, 0] and [−0.5, −0.5],
    so w_1 = [−0.5, 0], w_2 = [0.5, 0.5], average [0, 0.25], the pooled step (`local_train` on both patients). Two steps per
    round: w_1 = [−0.5, 0] − [σ(−0.5), 0] = [−0.8775, 0]; w_2 = [0.5, 0.5] − (σ(1) − 1)·[1, 1] = [0.7689, 0.7689]; average
    [−0.0543, 0.3845], against two pooled steps [−0.0311, 0.4689].
    """
    sites = [(np.asarray(X, float), np.asarray(y, float)) for X, y in sites]
    n = np.array([len(y) for _, y in sites], float)
    d = _A(sites[0][0]).shape[1]
    w = np.zeros(d) if w0 is None else np.array(w0, float)
    path = [w.copy()]
    for _ in range(int(rounds)):
        W = np.array([local_train(w, X, y, steps, lr, l2, clip, sigma, rng) for X, y in sites])
        w = (n[:, None] * W).sum(0) / n.sum()
        path.append(w.copy())
    return (w, np.array(path)) if history else w


def ridge_logistic(X, y, l2: float = 0.0, tol: float = 1e-10, max_iter: int = 100) -> np.ndarray:
    """The exact minimiser of the mean log loss plus (l2/2)·‖slopes‖², by Newton's method: the yardstick for every arm.

    🗣️ Plain: the weights that fit a set of patients best, found by a few large, curvature-aware jumps rather than many small
    steps; used as "the model you would get if all these records sat in one place".
    💻 Developer: A = [1 | X]; w = 0; repeat: p = σ(Aw); g = Aᵀ(p − y)/n + l2·w̃; H = Aᵀdiag(p(1 − p))A/n + l2·diag(0, 1…);
    w −= H⁻¹g until max|step| < tol. O(n·d² + d³) per step; d + 1 numbers out.
    🔬 Technical: F(w) = (1/n)Σ ℓ_i(w) + (λ/2)‖w̃‖² is convex, and strictly convex for λ > 0 (unique minimiser); Newton's method
    converges quadratically near it. With λ = 0 it is maximum likelihood and has no finite solution under separation.

    Hand-derived: x = [0,0,0,0,1,1,1,1], y = [0,0,0,1,0,1,1,1], l2 = 0: w = [−ln 3, 2 ln 3] = [−1.0986, 2.1972]
    (`classification.logistic_fit`'s case); any l2 > 0 shrinks the slope towards 0.
    """
    A, y = _A(X), np.asarray(y, float)
    pen = np.r_[0.0, np.ones(A.shape[1] - 1)] * l2
    w = np.zeros(A.shape[1])
    for _ in range(max_iter):
        p = sigmoid(A @ w)
        g = A.T @ (p - y) / len(y) + pen * w
        H = A.T @ (A * (p * (1 - p))[:, None]) / len(y) + np.diag(pen)
        step = np.linalg.solve(H, g)
        w = w - step
        if np.abs(step).max() < tol:
            break
    return w


def zcdp_epsilon(sigma: float, steps: int, delta: float, sensitivity: float = 1.0) -> float:
    """The privacy budget ε spent by `steps` uses of the Gaussian mechanism with noise multiplier σ, at failure chance δ.

    🗣️ Plain: ε measures how much one patient's record can change what the other sites and the centre see; smaller is more
    private (an ε of 1 means the chance of any particular message moves by a factor of at most e¹ ≈ 2.7, except with the tiny
    chance δ). Every noisy step spends a little; more steps, or less noise, spend more. If swapping one patient for another can
    move a site's sum twice as far as adding one (sensitivity 2), the same noise spends four times the running total.
    💻 Developer: ρ = steps·sensitivity²/(2σ²); ε = ρ + 2√(ρ·ln(1/δ)). σ and sensitivity are in units of the clip C. O(1).
    🔬 Technical: the Gaussian mechanism with L2 sensitivity ΔC and noise N(0, σ²C²) is (Δ²/(2σ²))-zCDP (Δ = 1 for adding or
    removing one clipped row, 2 for replacing one); zCDP composes by adding ρ; ρ-zCDP implies (ρ + 2√(ρ ln(1/δ)), δ)-DP (Bun
    and Steinke 2016, Prop. 1.3). An upper bound: tighter accountants (the Rényi or exact Gaussian conversions) give a smaller
    ε for the same σ.

    Hand-derived: σ = 10, 50 steps, δ = 10⁻⁵: ρ = 50/200 = 0.25; ε = 0.25 + 2·√(0.25·11.5129) = 0.25 + 2·1.6965 = 3.6431. With
    sensitivity 2, σ = 20 gives ρ = 50·4/800 = 0.25, the same ε.
    """
    if sigma <= 0:
        return float("inf")
    rho = steps * sensitivity ** 2 / (2 * sigma ** 2)
    return float(rho + 2 * np.sqrt(rho * np.log(1 / delta)))


def noise_multiplier(epsilon: float, steps: int, delta: float, sensitivity: float = 1.0) -> float:
    """The noise multiplier σ at which `steps` noisy steps spend exactly ε (the inverse of `zcdp_epsilon`).

    🗣️ Plain: given how much privacy may be spent in all, and how many noisy steps training takes, how much noise each step
    must carry. Halving ε, or quadrupling the steps, roughly doubles the noise; doubling the sensitivity (replacing a patient
    rather than adding one) exactly doubles it.
    💻 Developer: L = ln(1/δ); √ρ = √(L + ε) − √L; σ = sensitivity·√(steps/(2ρ)); ε = inf gives 0. O(1).
    🔬 Technical: solves ρ + 2√(ρL) = ε for ρ ≥ 0 (a quadratic in √ρ), then ρ = steps·Δ²/(2σ²) for σ.

    Hand-derived: ε = 3.6431, 50 steps, δ = 10⁻⁵ → √ρ = √15.1559 − √11.5129 = 3.8931 − 3.3931 = 0.5000, ρ = 0.25, σ = 10;
    with sensitivity 2, σ = 20.
    """
    if not np.isfinite(epsilon):
        return 0.0
    L = np.log(1 / delta)
    rho = (np.sqrt(L + epsilon) - np.sqrt(L)) ** 2
    return float(sensitivity * np.sqrt(steps / (2 * rho)))
