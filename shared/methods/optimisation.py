"""shared.methods.optimisation — batch, stochastic and mini-batch gradient descent, the noise of a mini-batch gradient,
the step-size limit set by curvature, and the loss floor a constant step size leaves (module 00, optimisation, 01);
Lagrange multipliers, the Lagrangian dual and its gap for selecting patients under shared resource limits (02);
the loss surface of a one-marker logistic model, gradient descent with momentum or Adam on many weight pairs at once,
and learning-rate schedules (step, cosine, warmup) (module 15, training dynamics, 15.03.01).

The objective is an average over patients, L(β) = (1/n) Σᵢ ℓᵢ(β). A variant is fixed by its batch size b: b = n is
batch gradient descent, b = 1 is stochastic gradient descent (SGD), anything between is mini-batch.

The constrained problem is a box linear programme: choose xᵢ ∈ [0, 1] (or {0, 1}) for each patient i to maximise
Σᵢ vᵢxᵢ subject to Ax ≤ C, where row r of the m×n matrix A holds what each patient uses of resource r and C[r] is how
much of it there is. λ ≥ 0 holds one Lagrange multiplier per resource."""
from __future__ import annotations

import numpy as np

__all__ = ["minibatch_descent", "minibatch_gradient_noise", "stable_rate_limit", "constant_rate_floor",
           "fractional_knapsack", "lagrangian_dual", "dual_subgradient", "box_lp", "box_ip", "box_ip_ties", "kkt_residuals",
           "one_marker_logistic", "lr_schedule", "descend"]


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


def _as_problem(value, A, capacity):
    v = np.asarray(value, float)
    A = np.atleast_2d(np.asarray(A, float))
    C = np.atleast_1d(np.asarray(capacity, float))
    return v, A, C


def fractional_knapsack(value, cost, capacity):
    """The analytic Lagrange solution when one resource limits the choice: best value first per unit of resource.

    🗣️ Plain: with one limited resource, such as staff-hours, and every patient worth the same, book the patients who
    use least of it first and keep going until it runs out; the last patient booked may only partly fit. The price of
    the resource is what that last patient is worth per hour they need: one more hour would buy that much more of them.
    💻 Developer: returns (x, lam). Sort by value/cost, highest first (stable, so ties keep list order); take whole
    patients while they fit, then the fraction of the next that fits. lam is that next patient's value/cost, or 0 when
    every patient fits. Patients with cost 0 and value > 0 are always taken. O(n log n) time, O(n) memory.
    🔬 Technical: max Σ vᵢxᵢ s.t. Σ cᵢxᵢ ≤ C, 0 ≤ xᵢ ≤ 1, cᵢ > 0. The Lagrangian L = Σ vᵢxᵢ − λ(Σ cᵢxᵢ − C) is
    maximised over the box by xᵢ = 1 when vᵢ − λcᵢ > 0 and xᵢ = 0 when < 0; λ* = v_k/c_k for the critical patient k
    makes C − Σ cᵢxᵢ = 0 attainable with x_k ∈ [0, 1] (Dantzig 1957). λ* is the right derivative of the optimum in C:
    at a capacity where a patient exactly fills it, the left and right derivatives differ and this returns the right.

    Hand-derived: value [1, 1, 1], cost [2, 3, 4], capacity 6: take 2 (4 left), take 3 (1 left), take 1/4 of the
    third; x = [1, 1, 0.25], λ = 1/4, optimum 2.25. Capacity 10: all fit, λ = 0.
    """
    v, c = np.asarray(value, float), np.asarray(cost, float)
    x = np.zeros(len(v))
    free = c <= 0
    x[free & (v > 0)] = 1.0
    left = float(capacity)
    ratio = np.where(free, np.inf, v / np.where(free, 1.0, c))
    for i in np.argsort(-ratio, kind="stable"):
        if free[i] or v[i] <= 0:
            continue
        if c[i] <= left:
            x[i], left = 1.0, left - c[i]
        else:
            x[i] = left / c[i]
            return x, float(ratio[i])
    return x, 0.0


def lagrangian_dual(value, A, capacity, lam):
    """The Lagrangian dual function g(λ) of the box programme, the schedule that attains it, and a subgradient.

    🗣️ Plain: put a price on each resource. Book every patient whose worth is more than the resources they use cost at
    those prices. The booked patients' worth, minus what they cost, plus what all the resources are worth at those
    prices, is a ceiling: no list that fits can do better. The lowest ceiling over all prices is the dual optimum.
    💻 Developer: returns (g, x, sub): reduced value r = v − Aᵀλ, x = 1[r > 0], g = λ·C + Σ max(r, 0),
    sub = C − A x (how much of each resource the priced list leaves over). O(m·n).
    🔬 Technical: g(λ) = max_{x∈[0,1]ⁿ} vᵀx − λᵀ(Ax − C) = λᵀC + Σᵢ (vᵢ − aᵢᵀλ)₊, convex and piecewise linear in λ.
    Weak duality: g(λ) ≥ vᵀx for every feasible x and every λ ≥ 0, fractional or whole. C − A x(λ) is a subgradient.
    Strong duality: min_{λ≥0} g(λ) equals the fractional (LP) optimum; for whole patients it can exceed the best
    whole list, and that excess is the duality gap.

    Hand-derived: value [1, 1, 1], A = [[2, 3, 4]], C = [6], λ = 1/4: r = [0.5, 0.25, 0], g = 1.5 + 0.75 = 2.25,
    x = [1, 1, 0], sub = 6 − 5 = 1. At λ = 0: g = 3, x = [1, 1, 1], sub = 6 − 9 = −3.
    """
    v, A, C = _as_problem(value, A, capacity)
    lam = np.atleast_1d(np.asarray(lam, float))
    r = v - A.T @ lam
    x = (r > 0).astype(float)
    return float(lam @ C + np.maximum(r, 0).sum()), x, C - A @ x


def dual_subgradient(value, A, capacity, lam0, step0: float, n_iter: int):
    """Numeric Lagrange by price adjustment: lower g(λ) with normalised subgradient steps of shrinking length.

    🗣️ Plain: start with a guess at the price of each resource. Book the patients worth more than their cost at those
    prices; if the booked list uses more of a resource than there is, raise its price; if it leaves some over, lower it.
    Take smaller and smaller adjustments, and the prices settle near the right ones.
    💻 Developer: returns (lams, gs), lams (n_iter + 1)×m, gs (n_iter + 1). Step t:
    λ ← max(0, λ − (step0/√(t+1))·sub/‖sub‖), sub from lagrangian_dual; λ stays put when sub = 0. O(n_iter·m·n) time.
    🔬 Technical: projected subgradient descent on the convex g over λ ≥ 0 (Shor 1985). With steps αₜ → 0 and
    Σ αₜ = ∞, min_{s≤t} g(λₛ) → min g; it is not a descent method, so g(λₜ) can rise between steps. The best value
    after t steps is within O(1/√t) of the minimum for a Lipschitz g. The primal x(λₜ) is whole-patient and need not
    fit: it jumps as λ crosses each patient's break-even price.

    Hand-derived: value [1, 1, 1], A = [[2, 3, 4]], C = [6], λ₀ = 0, step0 = 0.1: sub = −3, so λ₁ = 0 + 0.1 = 0.1;
    at 0.1 sub is still −3 (all three booked), so λ₂ = 0.1 + 0.1/√2 = 0.1707; the prices settle at 1/4.
    """
    v, A, C = _as_problem(value, A, capacity)
    lam = np.atleast_1d(np.asarray(lam0, float)).copy()
    lams, gs = [lam.copy()], []
    for t in range(n_iter):
        g, _, sub = lagrangian_dual(v, A, C, lam)
        gs.append(g)
        norm = np.linalg.norm(sub)
        if norm > 0:
            lam = np.maximum(0.0, lam - step0 / np.sqrt(t + 1) * sub / norm)
        lams.append(lam.copy())
    gs.append(lagrangian_dual(v, A, C, lam)[0])
    return np.array(lams), np.array(gs)


def box_lp(value, A, capacity):
    """Numeric fractional optimum and its Lagrange multipliers, by the HiGHS linear-programming solver (scipy).

    🗣️ Plain: the computer's answer to the same question, allowing parts of patients, from a standard solver; it also
    reports the price of each resource: how much more the best list would be worth with one more unit of it.
    💻 Developer: returns (x, lam, optimum) from scipy.optimize.linprog(−v, A_ub=A, b_ub=C, bounds=(0, 1),
    method='highs'); lam = −ineqlin.marginals (≥ 0). Dual simplex or interior point (polynomial time); memory O(m·n).
    🔬 Technical: max vᵀx s.t. Ax ≤ C, 0 ≤ x ≤ 1. The solver returns a basic optimal x (at most m patients
    fractional) and dual values λ ≥ 0 satisfying the KKT conditions (see kkt_residuals); λ_r is ∂(optimum)/∂C_r where
    that derivative exists. At a degenerate optimum λ is not unique and the solver returns one valid choice.

    Hand-derived: value [1, 1], A = [[1, 2], [2, 1]], C = [2, 2]: both limits bind at x = (2/3, 2/3), optimum 4/3;
    each patient breaks even, λ₁ + 2λ₂ = 1 and 2λ₁ + λ₂ = 1, so λ = (1/3, 1/3).
    """
    from scipy.optimize import linprog
    v, A, C = _as_problem(value, A, capacity)
    res = linprog(-v, A_ub=A, b_ub=C, bounds=(0, 1), method="highs")
    return res.x, -res.ineqlin.marginals, float(-res.fun)


def box_ip(value, A, capacity):
    """The best whole-patient list, by branch and bound in the HiGHS mixed-integer solver (scipy).

    🗣️ Plain: the best list when a patient is either operated on or not; no part-patients. It can never beat the
    best list that allows part-patients, and the difference between the two is the duality gap.
    💻 Developer: returns (x, optimum) from scipy.optimize.milp(−v, constraints=LinearConstraint(A, −∞, C),
    integrality=1, bounds=(0, 1)). Branch and bound: worst case exponential in n; memory grows with the search tree.
    🔬 Technical: max vᵀx s.t. Ax ≤ C, x ∈ {0, 1}ⁿ: a multidimensional knapsack, NP-hard. Branch and bound prunes
    with the LP bound of box_lp, which equals the Lagrangian dual bound min_{λ≥0} g(λ) because the box has integer
    vertices. With m resources an LP vertex has at most m fractional patients, so rounding them down loses less than
    m·max vᵢ: optimum_LP − optimum_IP < m·max vᵢ.

    Hand-derived: value [1, 1], A = [[1, 2], [2, 1]], C = [2, 2]: both patients together need (3, 3), too much; either
    alone fits, so the optimum is 1, against 4/3 with part-patients: a gap of 1/3.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    v, A, C = _as_problem(value, A, capacity)
    res = milp(-v, constraints=LinearConstraint(A, -np.inf, C), integrality=np.ones(len(v)), bounds=Bounds(0, 1))
    return np.round(res.x), float(-res.fun)


def box_ip_ties(value, A, capacity, tol: float = 1e-6):
    """Every whole-patient list as good as the best, where box_ip returns only one of them.

    🗣️ Plain: different lists can book the same, largest number of patients, and a solver hands back one without saying
    so. Go through the patients one at a time, booking or leaving out each; drop a half-made list as soon as the prices
    show that nothing added to it can match the best; keep every finished list that does match it.
    💻 Developer: returns (X, optimum), X a K×n array of 0/1, one row per tied list; lists that book earlier patients
    come first. Needs A ≥ 0; tol, for fitting and for tying, is HiGHS's mixed-integer tolerance. Depth-first over
    patients j = 0…n−1, carrying the worth booked, the capacity left and the patients booked; a branch is dropped when
    worth + lam·left + Σ_{k≥j} max(0, v_k − a_k·lam) < optimum, with lam from box_lp and the optimum from box_ip.
    O(m + n) per step; the steps, like the tied lists themselves, can be exponentially many in n (n identical patients
    with room for half of them tie in C(n, n/2) ways). Memory O(n² + K·n).
    🔬 Technical: once patients 0…j−1 are decided, worth w and capacity C′ left, weak duality on the undecided ones caps
    every completion at w + λᵀC′ + Σ_{k≥j} (v_k − a_kᵀλ)₊ for any λ ≥ 0, so a branch capped below the optimum holds no
    best list and none is lost. At λ* the cap at the root is the LP optimum, the lowest any prices give.

    Hand-derived: value [1, 1, 1], A = [[2, 3, 4]], C = [6]: 2 + 3 = 5 and 2 + 4 = 6 fit, 3 + 4 = 7 and all three do
    not, so the optimum is 2 patients and the tied lists are [1, 1, 0] and [1, 0, 1].
    """
    v, A, C = _as_problem(value, A, capacity)
    best = v @ box_ip(v, A, C)[0]
    lam = np.maximum(box_lp(v, A, C)[1], 0.0)
    rest = np.append(np.cumsum(np.maximum(v - A.T @ lam, 0)[::-1])[::-1], 0.0)   # the most the patients from j on can add
    done, stack = [], [(0, 0.0, C, ())]
    while stack:
        j, worth, left, booked = stack.pop()
        if worth + lam @ left + rest[j] < best - tol:
            continue
        if j == len(v):
            done.append((worth, booked))
            continue
        stack.append((j + 1, worth, left, booked))
        if (A[:, j] <= left + tol).all():
            stack.append((j + 1, worth + v[j], left - A[:, j], booked + (j,)))
    best = max(worth for worth, _ in done)
    lists = [booked for worth, booked in done if worth >= best - tol]
    X = np.zeros((len(lists), len(v)))
    for row, booked in zip(X, lists):
        row[list(booked)] = 1.0
    return X, float(best)


def kkt_residuals(value, A, capacity, x, lam) -> dict:
    """How far a schedule x and prices λ are from satisfying the Karush–Kuhn–Tucker (KKT) optimality conditions.

    🗣️ Plain: four checks that a list and its prices are the best: the list fits; no price is negative; a resource
    with some left over has price zero; and every patient worth more than their cost at those prices is booked, every
    patient worth less is not. All four at zero certify the list is the best one allowing part-patients.
    💻 Developer: returns a dict of four maxima: 'fits' max(Ax − C, 0); 'price ≥ 0' max(−λ, 0); 'slackness'
    |λ_r·(C − Ax)_r|; 'patients' max over i of (rᵢ)₊(1 − xᵢ) + (−rᵢ)₊xᵢ with r = v − Aᵀλ. O(m·n).
    🔬 Technical: for the box programme max vᵀx s.t. Ax ≤ C, 0 ≤ x ≤ 1, a feasible x is optimal iff some λ ≥ 0 has
    λ_r(C − Ax)_r = 0 for every r (complementary slackness) and xᵢ = 1 where rᵢ > 0, xᵢ = 0 where rᵢ < 0
    (stationarity of the Lagrangian with the box's own multipliers (rᵢ)₊ and (−rᵢ)₊). Linear constraints need no
    further qualification; the conditions are sufficient because the programme is convex.

    Hand-derived: value [1, 1, 1], A = [[2, 3, 4]], C = [6]: x = [1, 1, 0.25], λ = [0.25] gives all four 0.
    x = [1, 1, 1] with λ = [0] gives 'fits' 3 (it needs 9 of 6), the others 0.
    """
    v, A, C = _as_problem(value, A, capacity)
    x, lam = np.asarray(x, float), np.atleast_1d(np.asarray(lam, float))
    slack, r = C - A @ x, v - A.T @ lam
    return {"fits": float(np.maximum(-slack, 0).max()), "price ≥ 0": float(np.maximum(-lam, 0).max()),
            "slackness": float(np.abs(lam * slack).max()),
            "patients": float((np.maximum(r, 0) * (1 - x) + np.maximum(-r, 0) * x).max())}


def one_marker_logistic(theta, x, y) -> dict:
    """The log loss of a one-marker logistic model and its slope, for many (intercept, weight) pairs at once.

    🗣️ Plain: the model gives each patient the chance σ(b + w·reading). For any choice of the two settings b and w it
    says how wrong those chances are on the past patients (the loss) and which way each setting should move to make
    them less wrong (the slope). Drawn for every pair (b, w), the loss is a map with one valley: the loss surface.
    💻 Developer: theta (..., 2) holds [b, w]; x, y (..., n) broadcast against theta[..., None]. z = b + w·x;
    loss = mean(log(1 + e^z) − y·z), computed without overflow; r = σ(z) − y; grad = [mean r, mean r·x] (..., 2).
    Returns {'loss' (...), 'grad' (..., 2)}. O(n) per pair; memory O(pairs·n).
    🔬 Technical: L(b, w) = (1/n) Σᵢ [log(1 + e^{zᵢ}) − yᵢzᵢ], zᵢ = b + w xᵢ, the negative Bernoulli log-likelihood per
    patient; ∇L = (1/n) Σᵢ (σ(zᵢ) − yᵢ)(1, xᵢ); ∇²L = (1/n) Σᵢ σᵢ(1 − σᵢ)[[1, xᵢ], [xᵢ, xᵢ²]] ⪰ 0, so L is convex, and
    strictly convex with a unique finite minimiser when the two diagnoses are not separated by a cut on x.

    Hand-derived: x = [0, 1], y = [0, 1], (b, w) = (0, 0): both chances ½, loss ln 2 = 0.693147, slope
    [(½ − 1 + ½)/2, (½ − 1)·1/2] = [0, −0.25]. x = [0,0,0,0,1,1,1,1], y = [0,0,0,1,0,1,1,1] at (−ln 3, 2 ln 3): the
    chances are ¼ and ¾, the rates in each group, so the slope is [0, 0].
    """
    theta = np.asarray(theta, float)
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = theta[..., 0:1] + theta[..., 1:2] * x
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
    loss = np.mean(np.maximum(z, 0) + np.log1p(np.exp(-np.abs(z))) - y * z, -1)
    r = p - y
    return {"loss": loss, "grad": np.stack([r.mean(-1), (r * x).mean(-1)], -1)}


def lr_schedule(kind: str, peak: float, n_steps: int, warmup: int = 0, drops=(0.5, 0.75), factor: float = 0.1) -> np.ndarray:
    """The step size for every step of a training run: constant, dropped in steps, or eased down a cosine, with an
    optional linear warmup.

    🗣️ Plain: how long a stride to take at each step. *Constant* keeps one stride throughout. *Step* cuts it to a tenth
    at set points (half-way and three-quarters of the way, by default). *Cosine* shrinks it smoothly from the peak to
    nothing, slowly at first and last. *Warmup* starts with short strides and lengthens them to the peak before any of
    these begins.
    💻 Developer: t = 0 … T − 1 with T = n_steps − warmup; constant: peak; step: peak·factor^(number of drops d with
    t ≥ d·T); cosine: peak·½(1 + cos(πt/T)). Warmup prepends peak·(1 … warmup)/warmup. Returns an array of n_steps.
    O(n_steps).
    🔬 Technical: η_t for t = 0 … n − 1. Step decay is piecewise constant; cosine is η_t = η_max·½(1 + cos(πt/T))
    (Loshchilov and Hutter 2017, one cycle, no restart, floor 0); linear warmup is η_t = η_max(t + 1)/W for t < W. Every
    schedule here has finite Σ η_t, so none meets the Robbins–Monro conditions; they are budgets, not limits.

    Hand-derived: cosine, peak 1, 4 steps: [1, (1 + cos(π/4))/2, 0.5, (1 − cos(π/4))/2] = [1, 0.853553, 0.5,
    0.146447]. Step, 4 steps: [1, 1, 0.1, 0.01]. Constant with 2 warmup steps, 4 steps: [0.5, 1, 1, 1].
    """
    T = n_steps - warmup
    t = np.arange(T, dtype=float)
    if kind == "constant":
        rest = np.full(T, float(peak))
    elif kind == "step":
        rest = peak * factor ** (t[:, None] >= np.asarray(drops, float)[None, :] * T).sum(1)
    elif kind == "cosine":
        rest = peak * 0.5 * (1 + np.cos(np.pi * t / T))
    else:
        raise ValueError(f"kind must be 'constant', 'step' or 'cosine', not {kind!r}")
    return np.r_[peak * np.arange(1, warmup + 1) / warmup if warmup else np.empty(0), rest]


def descend(fun, theta0, lr, n_steps: int, how: str = "gd", momentum: float = 0.9, b2: float = 0.999,
            eps: float = 1e-8, schedule=None) -> dict:
    """Walk downhill on a loss surface with plain gradient descent, momentum or Adam; many walks side by side.

    🗣️ Plain: at each step, feel the slope underfoot and step against it. *Gradient descent* takes a stride in
    proportion to the slope. *Momentum* keeps nine-tenths of its last movement and adds the new push, like a sledge
    that gathers speed down a long gentle valley and is slowed when the slope keeps changing sign. *Adam* sizes each
    setting's stride by how large that setting's slopes have recently been, so every setting moves at about the same
    pace whatever its units.
    💻 Developer: fun(theta, t) → {'loss', 'grad'}; theta0 (..., p); lr broadcasts against theta (one step size per
    walk), times schedule[t] if a schedule (length n_steps) is given. "gd": θ ← θ − η g. "momentum": v ← μv − ηg,
    θ ← θ + v. "adam": autoencoders.adam_step with b1 = momentum. Returns {'path' (n_steps + 1, ...theta0.shape),
    'loss' (n_steps, ...): the loss at each step's starting point}. O(n_steps·cost(fun)); memory O(n_steps·size(θ)).
    🔬 Technical: near a minimiser with Hessian H, gradient descent contracts each eigen-direction by |1 − ηλ| per
    step (stable iff η < 2/λ_max; rate set by κ = λ_max/λ_min). Heavy-ball momentum (Polyak 1964) is stable for
    η < 2(1 + μ)/λ_max and, tuned, needs about √κ times fewer steps than κ. Adam (Kingma and Ba 2015) divides by a
    running root-mean-square of each coordinate's own gradient, which undoes a rescaling of the coordinates but not a
    rotation; with a constant η it hovers near the minimiser rather than settling.

    Hand-derived: L = θ²/2 (slope θ), θ₀ = 1, η = 0.5: gradient descent 1 → 0.5 → 0.25; momentum 0.5: v = −0.5,
    θ = 0.5, then v = 0.5·(−0.5) − 0.5·0.5 = −0.5, θ = 0. Adam, η = 0.1: the first step is η whatever the slope,
    1 → 0.9; the second, slope 0.9, gives m̂ = 0.18/0.19, v̂ = 0.001809/0.001999 and θ = 0.800412.
    """
    from .autoencoders import adam_step
    if how not in ("gd", "momentum", "adam"):
        raise ValueError(f"how must be 'gd', 'momentum' or 'adam', not {how!r}")
    theta = np.array(theta0, float)
    lr = np.asarray(lr, float)
    mult = np.ones(n_steps) if schedule is None else np.asarray(schedule, float)
    path, losses = np.empty((n_steps + 1,) + theta.shape), []
    path[0] = theta
    velocity, state = np.zeros_like(theta), {}
    for t in range(n_steps):
        out = fun(theta, t)
        losses.append(np.asarray(out["loss"], float))
        step = lr * mult[t]
        if how == "gd":
            theta = theta - step * out["grad"]
        elif how == "momentum":
            velocity = momentum * velocity - step * out["grad"]
            theta = theta + velocity
        else:
            theta = adam_step([theta.copy()], [np.asarray(out["grad"], float)], state, step, b1=momentum, b2=b2, eps=eps)[0]
        path[t + 1] = theta
    return {"path": path, "loss": np.array(losses)}
