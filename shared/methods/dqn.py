"""shared.methods.dqn — deep Q-networks from scratch (module 21, Deep Value-Based, 21.03.01): a two-ward bed simulator
with random arrivals and stays whose exact answers can be computed; the network that scores each bed choice (DQN, Mnih et
al. 2015) with replay and a separate target copy; and the additions of Rainbow (Hessel et al. 2018) as switches: double,
dueling, prioritised replay, n-step targets, categorical returns (C51) and noisy layers.

Conventions. One step is one hour. A state is s = (hour, high-care beds in use, ward beds in use, request), numbered in
that order with the request (0 none, 1 routine, 2 urgent) moving fastest. Choices: 0 ward bed, 1 high-care bed, 2 no bed
(the patient is transferred; with no request, nothing happens). A bed can be chosen only when a patient asks and the bed is
free. The unit never closes, so there is no last step: values are discounted sums of points to come, γ per hour. A plan
is one choice per state (S,), a batch of plans (..., S); Q tables are (..., S, 3). Ties: the first of 0, 1, 2.

What differs from the papers: inputs are 7 numbers, not screens, so there is no convolution; Adam, not RMSProp;
exploration by ε unless the layers are noisy; many runs are trained side by side, one per seed, sharing no numbers."""
from __future__ import annotations

import numpy as np

__all__ = ["bed_model", "bed_rule", "plan_value", "best_plan", "plan_rates", "bed_play", "greedy_plan", "q_target",
           "dueling_q", "categorical_projection", "replay_weights", "QNet", "dqn_loss_grad", "dqn_fit"]

SEED = 42
CHOICES = ("ward bed", "high-care bed", "no bed")
REQUESTS = ("none", "routine", "urgent")


def _binomial_kernel(beds: int, leave: float) -> np.ndarray:
    """K[n, m]: the chance that n patients become m by the next hour, each leaving with chance `leave`."""
    from math import comb
    K = np.zeros((beds + 1, beds + 1))
    for n in range(beds + 1):
        for m in range(n + 1):
            K[n, m] = comb(n, m) * (1 - leave) ** m * leave ** (n - m)
    return K


def bed_model(high: int = 4, ward: int = 8, routine: float = 0.40, urgent: float = 0.12, swing: float = 0.6,
              stay=(36.0, 30.0), pays=(1.0, 5.0, -10.0), risk: float = 0.4, harm: float = -5.0, gamma: float = 0.98,
              surge: float = 1.0) -> dict:
    """The two-ward unit: who asks for a bed each hour, what each choice pays, how beds empty.

    🗣️ Plain: a unit with 4 high-care and 8 ward beds. Each hour at most one patient asks for a bed: a routine patient
    (more by day than by night) or an urgent one. The bed manager gives a ward bed, a high-care bed, or no bed (a transfer
    elsewhere). Every patient in a bed goes home with a fixed chance each hour.
    💻 Developer: returns arrays over the S = 24·(high+1)·(ward+1)·3 states: hour, high, ward, request, legal (S, 3), mean
    points R (S, 3), the two possible payments good/bad and the chance of the bad one, the request chances p (24, 3), the
    leaving tables, γ, and X (S, 7), the network's inputs. pays = routine in any bed, urgent in a suitable bed, urgent
    transferred; an urgent patient in a ward bed pays `harm` with chance `risk`. O(S).
    🔬 Technical: a discounted Markov decision process, |A| = 3 with state-dependent legal sets. Requests in hour h:
    P(routine) = routine·(1 + swing·sin(2π(h − 8)/24)), P(urgent) constant; stays are geometric with the means in `stay`,
    so discharges are binomial and the state needs no patient's time so far. All numbers are assumptions.

    Hand-derived: an urgent patient in a ward bed: 0.6 × 5 + 0.4 × (−5) = 1. Defaults: 24 × 5 × 9 × 3 = 3240 states.
    """
    n = (24, high + 1, ward + 1, 3)
    h, c, w, k = (x.ravel() for x in np.indices(n))
    day = 1 + swing * np.sin(2 * np.pi * (np.arange(24) - 8) / 24)
    p = np.column_stack([np.zeros(24), routine * day * surge, np.full(24, urgent * surge)])
    p[:, 0] = 1 - p.sum(1)
    if p.min() < 0:
        raise ValueError("the chances of a request in an hour add to more than 1: lower routine, urgent or surge")
    legal = np.column_stack([(k > 0) & (w < ward), (k > 0) & (c < high), np.ones(len(k), bool)])
    r_ok, u_ok, u_out = pays
    good = np.zeros((len(k), 3))
    good[k == 1, :2] = r_ok
    good[k == 2] = (u_ok, u_ok, u_out)
    bad, chance = good.copy(), np.zeros_like(good)
    bad[k == 2, 0], chance[k == 2, 0] = harm, risk
    R = (1 - chance) * good + chance * bad
    X = np.column_stack([c / max(high, 1), w / max(ward, 1), np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24), k == 0, k == 1, k == 2])
    return {"shape": n, "hour": h, "high": c, "ward": w, "request": k, "p": p, "legal": legal, "R": R, "good": good,
            "bad": bad, "chance": chance, "gamma": gamma, "X": X.astype(np.float32),
            "leave": (_binomial_kernel(high, 1 / stay[0]), _binomial_kernel(ward, 1 / stay[1]))}


def bed_rule(model: dict, keep: int = 0, spill: bool = True) -> np.ndarray:
    """The bed manager's rule: urgent patients to high care, else the ward; routine to the ward if more than `keep` are free.

    🗣️ Plain: first come, first served (keep = 0), or the same but holding the last `keep` ward beds back for urgent patients.
    💻 Developer: plan (S,) of choices; spill = False transfers an urgent patient when high care is full. O(S).
    🔬 Technical: a trunk-reservation policy, blind to the hour and to how full high care is.

    Hand-derived: 8 ward beds, 7 in use, a routine patient: keep = 0 gives the ward bed (0), keep = 1 a transfer (2).
    """
    k, w, legal = model["request"], model["ward"], model["legal"]
    plan = np.full(len(k), 2)
    free = model["shape"][2] - 1 - w
    plan[(k == 1) & (free > keep)] = 0
    plan[(k == 2) & legal[:, 0] & spill] = 0
    plan[(k == 2) & legal[:, 1]] = 1
    return plan


def _q_all(model, W):
    """Q (..., 24, c, w, 3 requests, 3 choices) from W, the value of an hour before its request is known."""
    H, C, B, _ = model["shape"]
    Kc, Kw = model["leave"]
    U = Kc @ np.roll(W, -1, axis=-3) @ Kw.T                          # (..., 24, c, w): value of beds left in use
    R = model["R"].reshape(H, C, B, 3, 3)
    nxt = np.zeros(U.shape + (3, 3))
    nxt[...] = U[..., None, None]
    nxt[..., :, :-1, 1:, 0] = U[..., :, 1:, None]
    nxt[..., :-1, :, 1:, 1] = U[..., 1:, :, None]
    return np.where(model["legal"].reshape(H, C, B, 3, 3), R + model["gamma"] * nxt, -np.inf)


def _solve(model, plan=None, tol=1e-8):
    H, C, B, K = model["shape"]
    legal = model["legal"].reshape(H, C, B, 3, 3)
    lead = () if plan is None else plan.shape[:-1]
    idx = None if plan is None else plan.reshape(lead + (H, C, B, K))[..., None]
    W = np.zeros(lead + (H, C, B))
    Kc, Kw = model["leave"]
    R, g, p = model["R"].reshape(H, C, B, 3, 3), model["gamma"], model["p"]
    if plan is not None:                                              # reward and landing beds under the plan
        a = idx[..., 0]
        cc = np.arange(C)[:, None, None] + (a == 1)
        ww = np.arange(B)[None, :, None] + (a == 0)
        rw = np.take_along_axis(np.broadcast_to(R, lead + R.shape), idx, -1)[..., 0]
    while True:
        old = W[..., 0, :, :].copy()
        for h in range(H - 1, -1, -1):                                # backwards through the day
            U = Kc @ W[..., (h + 1) % H, :, :] @ Kw.T
            if plan is None:
                Q = np.full((C, B, 3, 3), -np.inf)
                Q[..., 2] = R[h, ..., 2] + g * U[..., None]
                Q[:, :-1, 1:, 0] = R[h, :, :-1, 1:, 0] + g * U[:, 1:, None]
                Q[:-1, :, 1:, 1] = R[h, :-1, :, 1:, 1] + g * U[1:, :, None]
                V = np.where(legal[h], Q, -np.inf).max(-1)
            else:
                flat = U.reshape(lead + (C * B,))
                j = (cc * B + ww)[..., h, :, :, :] if lead else (cc * B + ww)[h]
                V = rw[..., h, :, :, :] + g * np.take_along_axis(flat, j.reshape(lead + (-1,)), -1).reshape(j.shape)
            W[..., h, :, :] = V @ p[h]
        if np.abs(W[..., 0, :, :] - old).max() < tol:
            return W


def plan_value(model: dict, plan) -> dict:
    """What a plan is worth from every state, exactly, with no simulation.

    🗣️ Plain: the points a unit run by this plan would collect from now on, on average, hours soon counting more.
    💻 Developer: plan (..., S), a batch at once. Sweeps backwards through the day until the values at hour 0 move by less
    than 1e-8. Returns Q (..., S, 3), −inf where a choice is not allowed; V (..., S); W, the value of an hour before its
    request is known. O(plans · S) a sweep, about ln(1e10)/(24·(1 − γ)) sweeps.
    🔬 Technical: iterative policy evaluation, a γ²⁴-contraction per day; V^π = R_π + γ P_π V^π.

    Hand-derived: transfer everyone: each hour pays 0.12 × (−10) = −1.2 on average, so W = −1.2/(1 − 0.98) = −60.
    """
    plan = np.asarray(plan)
    W = _solve(model, plan)
    Q = _q_all(model, W).reshape(plan.shape + (3,))
    return {"Q": Q, "V": np.take_along_axis(Q, plan[..., None], -1)[..., 0], "W": W}


def greedy_plan(model: dict, Q, tol: float = 1e-9) -> np.ndarray:
    """The plan a table of scores implies: in each state the allowed choice with the highest score, ties to the first.

    🗣️ Plain: read the scores, skip beds that are full, take the best.
    💻 Developer: Q (..., S, 3) → (..., S) ints. O(size of Q).
    🔬 Technical: π(s) = argmax over the legal actions of Q(s, a).

    Hand-derived: scores (3, 5, 4) with high care full: the ward's 3 against no bed's 4 → 2, no bed.
    """
    Q = np.where(model["legal"], Q, -np.inf)
    return (Q >= Q.max(-1, keepdims=True) - tol).argmax(-1)


def best_plan(model: dict) -> dict:
    """The best possible plan and its values, by value iteration on the known rules: the answer a network is marked against.

    🗣️ Plain: work out, for every hour and every mix of full beds, the choice that pays most in the long run.
    💻 Developer: returns Q (S, 3), V, W, plan. O(S) a sweep; well under a second for 3,240 states.
    🔬 Technical: V* = max_a [R + γ P V*], the unique fixed point of a γ-contraction.

    Hand-derived: one bed that always empties within the hour, no night dip: every patient is taken, 0.4 × 1 + 0.12 × 5 =
    1 point an hour, so W = 1/(1 − 0.98) = 50.
    """
    W = _solve(model)
    Q = _q_all(model, W).reshape(-1, 3)
    plan = greedy_plan(model, Q)
    return {"Q": Q, "V": np.where(model["legal"], Q, -np.inf).max(-1), "W": W, "plan": plan}


def plan_rates(model: dict, plan, tol: float = 1e-10) -> dict:
    """What happens to patients under a plan in the long run: where each kind goes, points a day, how often each state is met.

    🗣️ Plain: run the unit for ever and count, of the urgent patients, how many got high care, a ward bed or a transfer.
    💻 Developer: pushes the chances of each bed count round the clock until a day changes nothing. Returns share (S,)
    summing to 1, points_per_day, placed (2, 3) shares for routine and urgent, per_day (2, 3) patients. O(S) a day.
    🔬 Technical: the stationary distribution of the 24-hour periodic chain; unique because beds can always empty.

    Hand-derived: the one-bed unit of best_plan: 24 points a day, all 24 × 0.12 = 2.88 urgent patients in high care.
    """
    H, C, B, K = model["shape"]
    plan, (Kc, Kw), p = np.asarray(plan).reshape(H, C, B, K), model["leave"], model["p"]
    m = np.zeros((C, B))
    m[0, 0] = 1.0
    occ = np.zeros((H, C, B))
    while True:
        first = m
        for h in range(H):
            occ[h] = m
            after = np.zeros((C, B))
            for k in range(K):
                a = plan[h, :, :, k]
                c, w = np.indices((C, B))
                np.add.at(after, (c + (a == 1), w + (a == 0)), m * p[h, k])
            m = Kc.T @ after @ Kw
        if np.abs(m - first).max() < tol:
            break
    share = (occ[..., None] * p[:, None, None, :] / H).ravel()
    flat = plan.ravel()
    table = np.array([[share[(model["request"] == k) & (flat == a)].sum() for a in range(3)] for k in (1, 2)])
    return {"share": share, "points_per_day": 24 * float(share @ model["R"][np.arange(len(flat)), flat]),
            "placed": table / table.sum(1, keepdims=True), "per_day": 24 * table}


class _Unit:
    """The simulator, one unit per run: uniform draws in, next state and points out."""

    def __init__(self, model, runs):
        self.m, self.runs = model, runs
        H, C, B, K = model["shape"]
        self.s = np.zeros(runs, int)
        self.cum = [np.cumsum(M, 1) for M in model["leave"]] + [np.cumsum(model["p"], 1)]

    def step(self, a, u):                                            # u (runs, 4): pay, high-care, ward, request
        m, s = self.m, self.s
        r = np.where(u[:, 0] < m["chance"][s, a], m["bad"][s, a], m["good"][s, a])
        h, c, w = (m["hour"][s] + 1) % 24, m["high"][s] + (a == 1), m["ward"][s] + (a == 0)
        c = np.minimum((u[:, 1, None] >= self.cum[0][c]).sum(1), m["shape"][1] - 1)
        w = np.minimum((u[:, 2, None] >= self.cum[1][w]).sum(1), m["shape"][2] - 1)
        k = np.minimum((u[:, 3, None] >= self.cum[2][h]).sum(1), 2)
        _, C, B, K = m["shape"]
        self.s = ((h * C + c) * B + w) * K + k
        return r, self.s


def bed_play(model: dict, plan, hours: int, seed: int = SEED, start: int = 0, runs: int = 1) -> dict:
    """Play a plan in the simulator, hour by hour, with random draws.

    🗣️ Plain: act out some weeks on the unit with dice for arrivals, discharges and harm.
    💻 Developer: returns states, choices, points, each (hours, runs). O(hours · runs).
    🔬 Technical: a sampled trajectory; its mean points an hour is consistent for plan_rates' figure.

    Hand-derived: transferring everyone from an empty unit leaves every bed empty at every hour.
    """
    env, u = _Unit(model, runs), np.random.default_rng(seed).random((hours, runs, 4))
    env.s = np.full(runs, start)
    S, A, Rw = (np.zeros((hours, runs), t) for t in (int, int, float))
    for t in range(hours):
        S[t] = env.s
        A[t] = np.asarray(plan)[env.s]
        Rw[t], _ = env.step(A[t], u[t])
    return {"states": S, "choices": A, "points": Rw}


def q_target(r, q_next_target, q_next_online=None, legal=None, gamma: float = 0.98) -> np.ndarray:
    """The number a score is trained towards: the points just seen, plus the discounted score of the best next choice.

    🗣️ Plain: "what I got, plus what the old copy of the network thinks the next hour is worth". Plain DQN lets that copy
    pick the best-looking choice and score it; double DQN lets the current network pick and the old copy score.
    💻 Developer: r (...), q tables (..., A); pass q_next_online for double DQN; legal masks choices. O(size of q).
    🔬 Technical: y = r + γ max_a Q(s′, a; θ⁻) (Mnih et al. 2015), or r + γ Q(s′, argmax_a Q(s′, a; θ); θ⁻) (van Hasselt,
    Guez and Silver 2016), never larger than the first, since the maximum bounds any entry.

    Hand-derived: r = 1, γ = 0.5, old copy (2, 4), current (3, 1): DQN 1 + 0.5 × 4 = 3; double 1 + 0.5 × 2 = 2.
    """
    qt = np.asarray(q_next_target, float)
    pick = qt if q_next_online is None else np.asarray(q_next_online, float)
    if legal is not None:
        pick = np.where(legal, pick, -np.inf)
    return np.asarray(r) + gamma * np.take_along_axis(qt, pick.argmax(-1)[..., None], -1)[..., 0]


def dueling_q(value, advantage) -> np.ndarray:
    """Scores from two streams: how good the hour is, and how much better each choice is than the average choice.

    🗣️ Plain: a full unit is a bad place to be whatever you do; learn that once, and the differences apart.
    💻 Developer: value (...), advantage (..., A) → (..., A). O(size).
    🔬 Technical: Q = V + A − mean_a A (Wang et al. 2016); subtracting the mean makes V and A identifiable.

    Hand-derived: V = 2, A = (3, 0, 0), mean 1: Q = (4, 1, 1).
    """
    A = np.asarray(advantage, float)
    return np.asarray(value, float)[..., None] + A - A.mean(-1, keepdims=True)


def categorical_projection(r, p_next, atoms, gamma: float = 0.98) -> np.ndarray:
    """Shift and shrink a distribution of future points, then share it out over a fixed row of values.

    🗣️ Plain: a bar chart of possible totals; add the points just seen, discount, and split each bar between the two
    nearest fixed positions.
    💻 Developer: r (...), p_next (..., Z), atoms evenly spaced (Z,) → (..., Z). O(size of p).
    🔬 Technical: the C51 projection Φ T̂ Z (Bellemare, Dabney and Munos 2017); keeps the mean unless values are clipped at
    the ends of the row.

    Hand-derived: atoms 0, 1, 2, all mass on 2, r = 0.5, γ = 0.5: the total 1.5 is split half to 1, half to 2.
    """
    atoms, p = np.asarray(atoms), np.asarray(p_next)
    Z, dz = len(atoms), atoms[1] - atoms[0]
    b = (np.clip(np.asarray(r)[..., None] + gamma * atoms, atoms[0], atoms[-1]) - atoms[0]) / dz
    lo = np.minimum(b.astype(int), Z - 2)
    up = b - lo
    flat = np.arange(int(np.prod(p.shape[:-1]))).reshape(p.shape[:-1] + (1,)) * Z
    n = p.size
    out = np.bincount((flat + lo).ravel(), (p * (1 - up)).ravel(), n) + np.bincount((flat + lo + 1).ravel(), (p * up).ravel(), n)
    return out.reshape(p.shape)


def replay_weights(priority, alpha: float = 0.6, beta: float = 0.4) -> tuple:
    """Prioritised replay: the chance each stored hour is drawn, and the weight that partly undoes the favouritism.

    🗣️ Plain: revisit surprising hours more often, but let each revisit count for less.
    💻 Developer: priority (N,) = size of last error → (chances, weights scaled so the largest is 1). O(N); dqn_fit draws
    with a sum tree in O(log N) and scales by the largest weight in the batch.
    🔬 Technical: P(i) = p_i^α/Σp^α, w_i = (N·P(i))^−β (Schaul et al. 2016); unbiased for the uniform loss only at β = 1.

    Hand-derived: priorities (1, 3), α = β = 1: chances (1/4, 3/4); weights (2, 2/3), scaled (1, 1/3).
    """
    p = np.asarray(priority, float) ** alpha
    P = p / p.sum()
    w = (len(P) * P) ** -beta
    return P, w / w.max()


class QNet:
    """R separate networks side by side: the inputs, two layers of `hidden` rectifiers, one score per choice (or one
    distribution over `atoms` values per choice).

    🗣️ Plain: a small network that reads the state of the unit and writes a score beside each choice.
    💻 Developer: forward(x (R, n, inputs)) → outputs (R, n, choices, atoms) and a cache; grad(cache, slopes) → one array per
    weight in P. O(R · n · hidden²). dueling splits the second layer: half feeds V, half feeds the advantages. noisy adds
    a learnt spread to every weight, with fresh noise from noise(rng); without eps the mean weights are used.
    🔬 Technical: y = W₃ᵀ relu(W₂ᵀ relu(W₁ᵀx + b₁) + b₂) + b₃; factorised Gaussian noise, σ₀ = 0.5 (Fortunato et al. 2018).

    Hand-derived: dueling with value 2 and advantages (3, 0, 0) must output (4, 1, 1), as dueling_q.
    """

    def __init__(self, runs, inputs, hidden, choices, atoms, dueling, noisy, rng):
        self.O, self.Z, self.dueling, self.noisy = choices + dueling, atoms, dueling, noisy
        sizes = (inputs, hidden, hidden, self.O * atoms)
        self.P = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            lim = 1 / np.sqrt(a) if noisy else np.sqrt(6 / a) if b == hidden else np.sqrt(3 / a) * 0.1
            self.P += [rng.uniform(-lim, lim, (runs, a, b)).astype(np.float32), np.zeros((runs, 1, b), np.float32)]
        if noisy:
            self.P += [np.full_like(p, 0.5 / np.sqrt(sizes[i // 2])) for i, p in enumerate(self.P)]
        self.mask = np.ones((hidden, self.O * atoms), np.float32)
        if dueling:                                                   # first half of layer 2 feeds V, the rest A
            half = hidden // 2
            self.mask[:half, atoms:] = 0
            self.mask[half:, :atoms] = 0

    def noise(self, rng):
        if not self.noisy:
            return None
        out, f = [], lambda x: np.sign(x) * np.sqrt(np.abs(x))
        for W in self.P[0:6:2]:
            R, a, b = W.shape
            i, o = f(rng.standard_normal((R, a, 1), np.float32)), f(rng.standard_normal((R, 1, b), np.float32))
            out += [i * o, o]
        return out

    def forward(self, x, P=None, eps=None):
        P = self.P if P is None else P
        L = P[:6] if eps is None else [m + s * e for m, s, e in zip(P[:6], P[6:], eps)]
        a1 = np.maximum(x @ L[0] + L[1], 0)
        a2 = np.maximum(a1 @ L[2] + L[3], 0)
        W3 = L[4] * self.mask
        y = (a2 @ W3 + L[5]).reshape(x.shape[:-1] + (self.O, self.Z))
        if self.dueling:
            y = y[..., :1, :] + y[..., 1:, :] - y[..., 1:, :].mean(-2, keepdims=True)
        return y, (x, a1, a2, L[2], W3)

    def grad(self, cache, dy, eps=None):                              # dy: slope of the loss in each output
        x, a1, a2, W2, W3 = cache
        if self.dueling:
            tot = dy.sum(-2, keepdims=True)
            dy = np.concatenate([tot, dy - tot / dy.shape[-2]], -2)
        d3 = dy.reshape(x.shape[:-1] + (-1,))
        d2 = (d3 @ W3.swapaxes(-1, -2)) * (a2 > 0)
        d1 = (d2 @ W2.swapaxes(-1, -2)) * (a1 > 0)
        T = lambda a, d: a.swapaxes(-1, -2) @ d
        G = [T(x, d1), d1.sum(-2, keepdims=True), T(a1, d2), d2.sum(-2, keepdims=True), T(a2, d3) * self.mask, d3.sum(-2, keepdims=True)]
        return G if eps is None else G + [g * e for g, e in zip(G, eps)]


def _softmax(y):
    e = np.exp(y - y.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def dqn_loss_grad(net, x, a, target, weight=None, eps=None) -> dict:
    """How wrong the chosen scores are on a batch, and the slope of that in every weight.

    🗣️ Plain: compare each score with its target; a miss beyond 1 pulls no harder than a miss of 1.
    💻 Developer: x (R, n, inputs), a (R, n), target (R, n), or (R, n, atoms) for distributions. Returns loss (R,), grads as
    net.P, size (R, n), the error priorities are made from. No slope flows through the target.
    🔬 Technical: Huber loss with threshold 1 (error clipping in Mnih et al. 2015), or cross-entropy −Σ m log p (C51), whose
    size is reported as the Kullback–Leibler divergence.

    Hand-derived: misses of 0.5 and 3: losses 0.125 and 2.5, slopes 0.5 and 1.
    """
    y, cache = net.forward(x, eps=eps)
    n, dy = x.shape[-2], np.zeros_like(y)
    w = np.ones(a.shape, np.float32) if weight is None else weight
    idx = a[..., None, None]
    chosen = np.take_along_axis(y, idx, -2)[..., 0, :]
    if net.Z == 1:
        err = chosen[..., 0] - target
        size = np.abs(err)
        loss = np.where(size <= 1, 0.5 * err ** 2, size - 0.5)
        d = np.clip(err, -1, 1)[..., None]
    else:
        p = _softmax(chosen)
        loss = -(target * np.log(p + 1e-12)).sum(-1)
        size = loss + (target * np.log(target + 1e-12)).sum(-1)       # Kullback–Leibler: the priority Rainbow uses
        d = p - target
    np.put_along_axis(dy, idx, (w[..., None] * d / n)[..., None, :].astype(y.dtype), -2)
    return {"loss": (w * loss).mean(-1), "grads": net.grad(cache, dy, eps), "size": size}


class _Tree:
    """A sum tree per run: draw a leaf with chance proportional to its priority in log2(leaves) steps."""

    def __init__(self, runs, leaves):
        self.n = 1 << int(np.ceil(np.log2(leaves)))
        self.t, self.r = np.zeros((runs, 2 * self.n)), np.arange(runs)[:, None]

    def set(self, i, p):
        i = i + self.n
        self.t[self.r, i] = p
        while i.flat[0] > 1:
            i = i // 2
            self.t[self.r, i] = self.t[self.r, 2 * i] + self.t[self.r, 2 * i + 1]

    def draw(self, u):
        i = np.ones(u.shape, int)
        u = u * self.t[:, 1:2]
        while i.flat[0] < self.n:
            left = self.t[self.r, 2 * i]
            right = (u >= left) & (self.t[self.r, 2 * i + 1] > 0)
            u, i = np.where(right, u - left, u), 2 * i + right
        return i - self.n, self.t[self.r, i] / self.t[:, 1:2]


def dqn_fit(model: dict, seeds=range(10), hours: int = 20_000, replay: int = 10_000, sync: int = 100, double: bool = False,
            dueling: bool = False, priority: bool = False, n_step: int = 1, atoms: int = 1, noisy: bool = False,
            hidden: int = 64, lr: float = 5e-4, batch: int = 32, warm: int = 500, explore=(1.0, 0.05, 0.3),
            scale: float = 10.0, support=(-6.0, 10.0), alpha: float = 0.5, beta: float = 0.4, every: int = 1000) -> dict:
    """Train deep Q-networks by running simulated units, one per seed, side by side.

    🗣️ Plain: each network runs its own unit. It mostly takes the best-scoring choice and sometimes tries another at random,
    writes every hour in a logbook (replay), and after each hour re-reads 32 old entries and corrects its scores
    towards targets given by an older copy of itself, refreshed every `sync` hours.
    💻 Developer: replay ≤ batch turns replay off: each update uses the latest `batch` hours in order. sync = 1 turns the old
    copy off. Switches: double, dueling, priority, n_step, atoms > 1 (C51 on `support`, in points/scale), noisy (then no ε).
    explore = (ε at the start, at the end, share of hours over which it falls); purely random for the first `warm` hours.
    Arms given the same seeds meet the same dice for requests, discharges and harm. First weights and batches come from
    one stream for the whole call. Returns hours (K,), Q (K, R, S, 3) in points at every `every` hours, points,
    states and choices (hours, R) as lived, and net. O(hours · R · batch · hidden²); memory O(hours · R).
    🔬 Technical: semi-gradient Q-learning on θ with targets from θ⁻; off-policy, bootstrapped and non-linear, so there is no
    convergence guarantee. n_step > 1 is used without off-policy correction, as in Rainbow (Hessel et al. 2018).

    Hand-derived: on the one-bed unit of best_plan the best plan takes every patient; a short run must find it.
    """
    from .autoencoders import adam_step
    seeds, X, legal = list(seeds), model["X"], model["legal"]
    R, g = len(seeds), model["gamma"]
    draws = [np.random.default_rng([s, 0]).random((hours, 6)) for s in seeds]    # the unit's luck and the coin for trying
    U = np.stack(draws, 1)
    rng = np.random.default_rng([seeds[0], 1])
    net = QNet(R, X.shape[1], hidden, 3, atoms, dueling, noisy, rng)
    Pt, opt = [p.copy() for p in net.P], {}
    z = np.linspace(*support, atoms, dtype=np.float32) if atoms > 1 else np.zeros(1, np.float32)
    mean = (lambda y: y[..., 0]) if atoms == 1 else (lambda y: _softmax(y) @ z)
    env, row = _Unit(model, R), np.arange(R)[:, None]
    S, A, Rw = np.zeros((R, hours + 1), int), np.zeros((R, hours), int), np.zeros((R, hours), np.float32)
    tree, top = (_Tree(R, hours), np.ones((R, 1))) if priority else (None, None)
    disc, marks, Qs, losses = g ** np.arange(n_step), [], [], []

    def table():
        return mean(net.forward(np.broadcast_to(X, (R,) + X.shape))[0]) * scale

    marks.append(0), Qs.append(table())
    for t in range(hours):
        s, u = env.s, U[t]
        q = np.where(legal[s], mean(net.forward(X[s][:, None], eps=net.noise(rng))[0])[:, 0], -np.inf)
        a = q.argmax(-1)
        e0, e1, part = explore
        rate = 0.0 if noisy else max(e1, e0 - (e0 - e1) * t / (part * hours))
        if t < warm:
            rate = 1.0
        tries = np.where(legal[s], (np.cumsum(legal[s], 1) - 1), -1)
        rand = (tries == (u[:, 5] * legal[s].sum(1)).astype(int)[:, None]).argmax(1)
        a = np.where(u[:, 4] < rate, rand, a)
        r, s2 = env.step(a, u)
        S[:, t], A[:, t], Rw[:, t], S[:, t + 1] = s, a, r / scale, s2
        newest, oldest = t - n_step + 1, max(0, t + 1 - replay)       # memory: hours whose n-step sum is complete
        if priority and newest >= 0:
            tree.set(np.full((R, 1), newest), top)
            if oldest > 0:
                tree.set(np.full((R, 1), oldest - 1), 0.0)
        if t >= warm:
            w = None
            if priority:
                i, P = tree.draw((np.arange(batch) + rng.random((R, batch))) / batch)
                b = beta + (1 - beta) * t / hours
                w = ((newest - oldest + 1) * P) ** -b
                w = (w / w.max(1, keepdims=True)).astype(np.float32)
            elif replay > batch:
                i = rng.integers(oldest, newest + 1, (R, batch))
            else:                                                     # no replay: the latest hours, in order
                i = np.broadcast_to(np.arange(newest - batch + 1, newest + 1), (R, batch))
            rn = sum(disc[k] * Rw[row, i + k] for k in range(n_step))
            nx = S[row, i + n_step]
            y2 = net.forward(X[nx], Pt if sync > 1 else None, net.noise(rng))[0]
            pick = mean(net.forward(X[nx], eps=net.noise(rng))[0]) if double else mean(y2)
            pick = np.where(legal[nx], pick, -np.inf).argmax(-1)
            nxt = np.take_along_axis(y2, pick[..., None, None], -2)[..., 0, :]
            y = rn + g ** n_step * nxt[..., 0] if atoms == 1 else categorical_projection(rn, _softmax(nxt), z, g ** n_step)
            out = dqn_loss_grad(net, X[S[row, i]], A[row, i], y.astype(np.float32), w, eps := net.noise(rng))
            adam_step(net.P, out["grads"], opt, lr=lr, eps=1e-6)
            if priority:
                p = (out["size"] + 1e-3) ** alpha
                tree.set(i, p)
                top = np.maximum(top, p.max(1, keepdims=True))
            if sync > 1 and (t + 1) % sync == 0:
                Pt = [p.copy() for p in net.P]
        if (t + 1) % every == 0:
            marks.append(t + 1), Qs.append(table())
    return {"hours": np.array(marks), "Q": np.stack(Qs), "points": Rw.T * scale, "states": S[:, :hours].T, "choices": A.T,
            "net": net}
