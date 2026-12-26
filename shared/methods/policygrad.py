"""shared.methods.policygrad — policy-gradient methods from scratch (module 21, Policy-Based, 21.04.01): a dose-titration
simulator small enough to solve exactly, a network that gives the chance of each dose change, and the learners that adjust
it: REINFORCE (Williams 1992) with four ways of giving credit, PPO's clipped objective (Schulman et al. 2017), an entropy
bonus, and soft actor-critic with whole-number choices (Haarnoja et al. 2018; Christodoulou 2019).

Conventions. One course is T visits. A state is s = (visit, pressure, dose), numbered in that order with the dose moving
fastest. Choices: 0 one step down, 1 hold, 2 one step up; a step past either end leaves the dose where it is. The points of
a visit are read at the next visit. Nothing is discounted. A policy is a table pi (..., S, 3) of chances; leading axes are a
batch, one entry per seed. Many runs are trained side by side, one per seed, sharing no random numbers."""
from __future__ import annotations

import numpy as np

__all__ = ["titration_model", "titration_rule", "policy_value", "best_policy", "occupancy", "course_rates", "titration_play",
           "softmax", "entropy", "greedy", "credit", "clipped_objective", "logit_grad", "PolicyNet", "true_gradient",
           "pg_fit", "sac_fit"]

CHOICES = ("step down", "hold", "step up")
STEP = np.array([-1, 0, 1])


def titration_model(effect: float = 7.0, untreated: float = 165.0, visits: int = 10, doses: int = 7, pull: float = 0.5,
                    noise: float = 5.0, target=(120, 140), low: float = 105.0, high: float = 160.0,
                    points=(1.0, -6.0, -1.0), start=(155, 175), flag: float = 0.0) -> dict:
    """A blood-pressure tablet adjusted one step at a time over ten visits.

    🗣️ Plain: at each visit the nurse reads the pressure and moves the dose down a step, holds it, or moves it up a step.
    By the next visit the pressure has drifted half-way to where that dose would settle it, plus chance. A visit in the
    target range earns a point; a pressure so low the patient may faint costs six; a very high one costs one.
    💻 Developer: returns K (doses, X, X), the chance of each next pressure given the NEW dose and the present pressure;
    r (X,), points by next pressure; first (X,), the chance of each first pressure; shape (T, X, doses); z (S, 4), scaled
    network inputs, the last being `flag`; next_dose (doses, 3). O(doses · X²).
    🔬 Technical: a finite-horizon Markov decision process. X′ = X + pull·(untreated − effect·d′ − X) + N(0, noise²),
    rounded to the 5-mmHg grid 80, 85, …, 190 (tails go to the end cells). Every number is an assumption.

    Hand-derived: pressure 165, dose 0 to 1, effect 7: the next mean is 165 + 0.5 × (158 − 165) = 161.5. States: 10 × 23 × 7 = 1610.
    """
    from math import erf, sqrt
    x = np.arange(80.0, 191.0, 5.0)
    d = np.arange(doses)
    mean = x[None] + pull * (untreated - effect * d[:, None] - x[None])
    cut = np.concatenate([[-np.inf], (x[1:] + x[:-1]) / 2, [np.inf]])
    cdf = np.vectorize(lambda v: 0.5 * (1 + erf(v / sqrt(2))))((cut - mean[..., None]) / noise)
    ok, faint, very = points
    r = np.where((x >= target[0]) & (x < target[1]), ok, 0.0) + np.where(x < low, faint, 0.0) + np.where(x >= high, very, 0.0)
    first = ((x >= start[0]) & (x <= start[1])).astype(float)
    t, i, j = (a.ravel() for a in np.indices((visits, len(x), doses)))
    z = np.column_stack([(t - (visits - 1) / 2) / (visits / 2), (x[i] - 130) / 20, (j - (doses - 1) / 2) / 3, np.full(len(t), flag)])
    return {"shape": (visits, len(x), doses), "x": x, "K": np.diff(cdf, axis=-1), "r": r, "first": first / first.sum(), "z": z,
            "next_dose": np.clip(d[:, None] + STEP, 0, doses - 1), "visit": t, "pressure": x[i], "dose": j, "target": target, "low": low}


def titration_rule(model: dict) -> np.ndarray:
    """The clinic's rule: above the range, one step up; below it, one step down; in range, hold.

    🗣️ Plain: too high, go up; too low, go down; otherwise leave it alone.
    💻 Developer: a table (S, 3) of zeros and ones. O(S).
    🔬 Technical: a deterministic policy that reads the pressure only, not the dose or the visit.

    Hand-derived: 145 gives step up, 130 hold, 115 step down (target 120 to 139).
    """
    p, (lo, hi) = model["pressure"], model["target"]
    return np.eye(3)[np.where(p >= hi, 2, np.where(p < lo, 0, 1))]


def softmax(z) -> np.ndarray:
    """Turn three scores into three chances that add to 1.

    🗣️ Plain: a higher score gets a bigger share.
    💻 Developer: exp(z − max) / sum, over the last axis.
    🔬 Technical: π(a|s) = exp z_a / Σ_b exp z_b.

    Hand-derived: scores ln 1, ln 2, ln 1 give 0.25, 0.50, 0.25.
    """
    z = np.asarray(z, float)
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def entropy(pi) -> np.ndarray:
    """How undecided a policy is: 0 when one choice is certain, ln 3 = 1.10 when all three are equally likely.

    🗣️ Plain: how hard it is to guess what the policy will do next.
    💻 Developer: −Σ p ln p over the last axis, with 0 ln 0 = 0.
    🔬 Technical: Shannon entropy in nats.

    Hand-derived: (0.5, 0.5, 0) gives ln 2 = 0.6931.
    """
    pi = np.asarray(pi, float)
    return -(pi * np.log(np.where(pi > 0, pi, 1.0))).sum(-1)


def greedy(pi) -> np.ndarray:
    """The policy that always takes the likeliest choice (first of ties).

    🗣️ Plain: stop rolling the dice and do what it does most often.
    💻 Developer: one-hot of the arg-max, same shape.
    🔬 Technical: the mode of π(·|s).

    Hand-derived: (0.2, 0.5, 0.3) becomes (0, 1, 0).
    """
    return np.eye(3)[np.argmax(pi, -1)]


def _look_ahead(model, V):
    """Q (..., X, D, 3) from V (..., X, D) at the next visit: points at the next pressure plus what follows."""
    Q_new = np.einsum("dxy,...yd->...xd", model["K"], model["r"][:, None] + V)       # by NEW dose
    return Q_new[..., model["next_dose"]]


def policy_value(model: dict, pi, alpha: float = 0.0) -> dict:
    """What a policy is worth from every state, exactly, with no simulation.

    🗣️ Plain: the points a patient would collect over the rest of the course, on average, if this policy chose the doses.
    💻 Developer: pi (..., S, 3), a batch at once; backwards from the last visit. Returns Q (..., S, 3), V (..., S) and
    worth (...), the average over first pressures at dose 0. With alpha > 0, entropy is paid for as well. O(S · X).
    🔬 Technical: V_t = Σ_a π(a|s)·Q_t(s, a) + α H(π(·|s)); Q_t(s, a) = E[r(X′) + V_{t+1}(X′, d′)]; V_T = 0.

    Hand-derived: with one visit, holding dose 0 at 165 stays centred on 165, where P(X′ ≥ 160 cell) = Φ(1.5) = 0.9332, so
    Q = −0.9332.
    """
    T, X, D = model["shape"]
    pi = np.asarray(pi, float)
    lead = pi.shape[:-2]
    P = pi.reshape(lead + (T, X, D, 3))
    H = alpha * entropy(P) if alpha else np.zeros(lead + (T, X, D))
    Q, V, nxt = np.zeros(P.shape), np.zeros(P.shape[:-1]), np.zeros(lead + (X, D))
    for t in range(T - 1, -1, -1):
        Q[..., t, :, :, :] = _look_ahead(model, nxt)
        nxt = V[..., t, :, :] = (P[..., t, :, :, :] * Q[..., t, :, :, :]).sum(-1) + H[..., t, :, :]
    return {"Q": Q.reshape(lead + (-1, 3)), "V": V.reshape(lead + (-1,)), "worth": V[..., 0, :, 0] @ model["first"]}


def best_policy(model: dict, alpha: float = 0.0) -> dict:
    """The best policy there is, found by working backwards; with alpha > 0, the best when being undecided is also paid.

    🗣️ Plain: the answer key.
    💻 Developer: returns pi (S, 3), Q and V. O(S · X).
    🔬 Technical: V_t = max_a Q_t at α = 0; otherwise V_t = α ln Σ_a exp(Q_t/α) and π = softmax(Q_t/α).

    Hand-derived: Q = (0, ln 2, 0) at α = 1 gives π = (0.25, 0.5, 0.25) and V = ln 4.
    """
    T, X, D = model["shape"]
    Q, V, nxt = np.zeros((T, X, D, 3)), np.zeros((T, X, D)), np.zeros((X, D))
    for t in range(T - 1, -1, -1):
        Q[t] = _look_ahead(model, nxt)
        m = Q[t].max(-1)
        nxt = V[t] = m if alpha == 0 else m + alpha * np.log(np.exp((Q[t] - m[..., None]) / alpha).sum(-1))
    pi = greedy(Q.round(12)) if alpha == 0 else softmax(Q / alpha)
    return {"pi": pi.reshape(-1, 3), "Q": Q.reshape(-1, 3), "V": V.ravel(), "worth": V[0, :, 0] @ model["first"]}


def occupancy(model: dict, pi) -> np.ndarray:
    """How often each state is met in a course run by this policy.

    🗣️ Plain: where patients on this policy actually go.
    💻 Developer: (..., S); each visit's block adds to 1. Forwards from the first visit. O(S · X).
    🔬 Technical: μ_{t+1}(x′, d′) = Σ_{x, d, a} μ_t(x, d) π(a|t, x, d) K_{d′}(x, x′) 1[d′ = next(d, a)].

    Hand-derived: the first block is the spread of first pressures at dose 0, 1/5 on each of 155 to 175.
    """
    T, X, D = model["shape"]
    pi = np.asarray(pi, float)
    lead = pi.shape[:-2]
    P = pi.reshape(lead + (T, X, D, 3))
    mu = np.zeros(lead + (T, X, D))
    mu[..., 0, :, 0] = model["first"]
    for t in range(T - 1):
        move = mu[..., t, :, :, None] * P[..., t, :, :, :]
        new = np.zeros(lead + (X, D))
        for d in range(D):
            for a in range(3):
                new[..., model["next_dose"][d, a]] += move[..., d, a]
        mu[..., t + 1, :, :] = np.einsum("...xd,dxy->...yd", new, model["K"])
    return mu.reshape(lead + (-1,))


def course_rates(model: dict, pi) -> dict:
    """What patients on this policy go through: visits in range, chance of ever being too low, dose at the end.

    🗣️ Plain: of ten follow-up readings, how many are in range; and out of 100 patients, how many are ever dangerously low.
    💻 Developer: exact, no simulation. Returns in_range (visits per course), ever_low (a chance), dose (mean last dose). Batches allowed.
    🔬 Technical: expectations under the chain; ever_low propagates the mass that has not yet been below `low`.

    Hand-derived: if no pressure counts as low, ever_low = 0; if every pressure does, ever_low = 1.
    """
    T, X, D = model["shape"]
    pi = np.asarray(pi, float)
    lead = pi.shape[:-2]
    P = pi.reshape(lead + (T, X, D, 3))
    lo, hi = model["target"]
    ok, bad = (model["x"] >= lo) & (model["x"] < hi), model["x"] < model["low"]
    m, safe = np.zeros(lead + (X, D)), np.zeros(lead + (X, D))
    m[..., 0] = safe[..., 0] = model["first"]
    seen = 0.0
    for t in range(T):
        out = []
        for q in (m, safe):
            move, new = q[..., None] * P[..., t, :, :, :], np.zeros(lead + (X, D))
            for d in range(D):
                for a in range(3):
                    new[..., model["next_dose"][d, a]] += move[..., d, a]
            out.append(np.einsum("...xd,dxy->...yd", new, model["K"]))
        m, safe = out
        safe[..., bad, :] = 0
        seen = seen + m[..., ok, :].sum((-1, -2))
    return {"in_range": seen, "ever_low": 1 - safe.sum((-1, -2)), "dose": (m.sum(-2) * np.arange(D)).sum(-1)}


def titration_play(model: dict, pi, u) -> dict:
    """Run courses: one patient per row of random numbers.

    🗣️ Plain: treat some simulated patients and write everything down.
    💻 Developer: pi (N, S, 3); u (N, patients, 2T + 1) uniforms, so the same u gives different policies the same luck.
    Returns s, a, r, each (N, patients, T), and last, the final pressure's index. O(N · patients · T · X).
    🔬 Technical: inverse-CDF draws of the first pressure, then a_t ~ π(·|s_t) and X_{t+1} ~ K.

    Hand-derived: u = 0 throughout takes the first choice (step down) and the lowest first pressure, 155.
    """
    T, X, D = model["shape"]
    pi, u = np.asarray(pi, float), np.asarray(u, float)
    N, n, _ = u.shape
    cp, ck = pi.cumsum(-1), model["K"].cumsum(-1)
    pick = lambda c, v: np.minimum((v[..., None] >= c / c[..., -1:]).sum(-1), c.shape[-1] - 1)
    x, d = pick(np.broadcast_to(model["first"].cumsum(), (N, n, X)), u[..., 0]), np.zeros((N, n), int)
    s, a, r = (np.zeros((N, n, T), int), np.zeros((N, n, T), int), np.zeros((N, n, T)))
    row = np.arange(N)[:, None]
    for t in range(T):
        s[..., t] = (t * X + x) * D + d
        a[..., t] = pick(cp[row, s[..., t]], u[..., 2 * t + 1])
        d = model["next_dose"][d, a[..., t]]
        x = pick(ck[d, x], u[..., 2 * t + 2])
        r[..., t] = model["r"][x]
    return {"s": s, "a": a, "r": r, "last": x}


def credit(r, how: str = "to go", v=None, lam: float = 0.95) -> np.ndarray:
    """How much praise or blame each dose change gets.

    🗣️ Plain: "whole" gives every choice the points of the whole course; "to go" only the points that came after it;
    "baseline" the points that came after it minus what was expected; "gae" leans partly on the expectation of the next visit.
    💻 Developer: r (..., T); v (..., T), the critic's expectation at each visit (needed by "baseline" and "gae"). O(T).
    🔬 Technical: G = Σ_t r_t; G_t = Σ_{k≥t} r_k; G_t − v(s_t); and generalised advantage estimation (Schulman et al.
    2016), Σ_k λ^k δ_{t+k} with δ_t = r_t + v(s_{t+1}) − v(s_t), v = 0 after the last visit; λ = 1 is "baseline".

    Hand-derived: r = (0, 1, 1): whole (2, 2, 2), to go (2, 2, 1); with v = (1, 1.5, 0.5), baseline (1, 0.5, 0.5) and
    λ = 0: (0 + 1.5 − 1, 1 + 0.5 − 1.5, 1 − 0.5) = (0.5, 0, 0.5).
    """
    r = np.asarray(r, float)
    if how == "whole":
        return np.repeat(r.sum(-1, keepdims=True), r.shape[-1], -1)
    if how == "to go":
        return r[..., ::-1].cumsum(-1)[..., ::-1]
    if how not in ("baseline", "gae"):
        raise ValueError(f"how: 'whole', 'to go', 'baseline' or 'gae', not {how!r}")
    v, lam = np.asarray(v, float), 1.0 if how == "baseline" else lam
    delta = r + np.concatenate([v[..., 1:], np.zeros_like(v[..., :1])], -1) - v
    out, run = np.zeros_like(delta), 0.0
    for t in range(r.shape[-1] - 1, -1, -1):
        run = delta[..., t] + lam * run
        out[..., t] = run
    return out


def clipped_objective(ratio, adv, clip: float | None = 0.2):
    """PPO's score for one choice, and whether it still pushes.

    🗣️ Plain: praise moves a choice's chance, but once it has moved by a fifth in the praised direction, that visit stops
    pushing; blame that has not yet been acted on still pushes.
    💻 Developer: returns (objective, slope in ratio). clip=None is the plain product ratio · adv. O(1).
    🔬 Technical: L = min(ρA, clip(ρ, 1 − ε, 1 + ε)A), ρ = π_new(a|s)/π_old(a|s); ∂L/∂ρ = A, or 0 where the clipped branch is
    strictly the smaller.

    Hand-derived: with ε = 0.2, ρ = 1.5, A = 2 gives 2.4 and slope 0; ρ = 1.5, A = −2 gives −3 and slope −2; ρ = 0.5, A = −2 gives −1.6 and slope 0.
    """
    ratio, adv = np.asarray(ratio, float), np.asarray(adv, float)
    plain = ratio * adv
    if clip is None:
        return plain, adv + 0 * ratio
    held = np.clip(ratio, 1 - clip, 1 + clip) * adv
    return np.minimum(plain, held), np.where(held < plain, 0.0, adv + 0 * ratio)


def logit_grad(pi, a, w, alpha: float = 0.0) -> np.ndarray:
    """The push on the three scores behind a choice.

    🗣️ Plain: the chosen score goes up by its credit times how unlikely the choice was; the other two go down.
    💻 Developer: pi (..., 3), a (...), w (...); gradient of w·ln π(a) + alpha·entropy, to be climbed. O(1) each.
    🔬 Technical: ∂ ln π(a)/∂z = e_a − π; ∂H/∂z_b = −π_b (ln π_b + H).

    Hand-derived: π = (0.25, 0.5, 0.25), a = 2, w = 2 gives (−0.5, −1, 1.5).
    """
    pi = np.asarray(pi, float)
    g = np.asarray(w, float)[..., None] * (np.eye(3)[a] - pi)
    return g + alpha * -pi * (np.log(np.maximum(pi, 1e-300)) + entropy(pi)[..., None]) if alpha else g


class PolicyNet:
    """A network with one hidden layer, many copies side by side: inputs → tanh units → outputs.

    🗣️ Plain: an adjustable formula from (visit, pressure, dose) to three scores, or to one expected number.
    💻 Developer: P = [W1, b1, W2, b2], each with a leading axis of N copies; forward(z) for z (n, 4) or (N, n, 4);
    backward(g) returns the gradients of Σ g·output, summed over the rows; step(grads, lr) moves DOWN them with Adam.
    O(N · n · hidden).
    🔬 Technical: f(z) = tanh(zW₁ + b₁)W₂ + b₂; W₁ ~ N(0, 1/4), W₂ ~ 0.01·N(0, 1/hidden), so a new policy is near uniform.

    Hand-derived: with W₂ = 0 and b₂ = (0, ln 2, 0) every state gets chances 0.25, 0.50, 0.25.
    """

    def __init__(self, seeds, out: int, hidden: int = 32, small: float = 0.01):
        rngs = [np.random.default_rng(s) for s in seeds]
        N = len(rngs)
        self.P = [np.stack([g.normal(0, 0.5, (4, hidden)) for g in rngs]), np.stack([g.normal(0, 0.5, (1, hidden)) for g in rngs]),
                  np.stack([g.normal(0, small / hidden ** 0.5, (hidden, out)) for g in rngs]), np.zeros((N, 1, out))]
        self.m, self.s, self.k = [0 * p for p in self.P], [0 * p for p in self.P], 0

    def forward(self, z, P=None):
        W1, b1, W2, b2 = self.P if P is None else P
        self.z, self.h = z, np.tanh(z @ W1 + b1)
        return self.h @ W2 + b2

    def backward(self, g):
        back = (g @ self.P[2].swapaxes(-1, -2)) * (1 - self.h ** 2)
        z = np.broadcast_to(self.z, g.shape[:-1] + (self.z.shape[-1],))
        return [z.swapaxes(-1, -2) @ back, back.sum(-2, keepdims=True), self.h.swapaxes(-1, -2) @ g, g.sum(-2, keepdims=True)]

    def step(self, grads, lr: float):
        self.k += 1
        for p, g, m, s in zip(self.P, grads, self.m, self.s):
            m += 0.1 * (g - m)
            s += 0.001 * (g * g - s)
            p -= lr * (m / (1 - 0.9 ** self.k)) / (np.sqrt(s / (1 - 0.999 ** self.k)) + 1e-8)


def true_gradient(model: dict, net: PolicyNet) -> np.ndarray:
    """The exact slope of a policy's worth in every weight, with no patients at all.

    🗣️ Plain: the direction the estimates from real courses are trying to guess.
    💻 Developer: (N, weights), flattened in the order of net.P. One exact evaluation and one backward pass over all S states.
    🔬 Technical: the policy-gradient theorem, ∇J = Σ_s μ(s) Σ_a ∇π(a|s) Q(s, a) = Σ_s μ(s) Σ_a π(a|s)[Q(s, a) − V(s)] ∇z_a.

    Hand-derived: agrees with finite differences of policy_value in the output biases (tested).
    """
    pi = softmax(net.forward(model["z"]))
    v, mu = policy_value(model, pi), occupancy(model, pi)
    g = net.backward(mu[..., None] * pi * (v["Q"] - v["V"][..., None]))
    return np.concatenate([p.reshape(len(p), -1) for p in g], 1)


def pg_fit(model, seeds=range(10), rounds: int = 200, patients: int = 20, how: str = "baseline", lam: float = 0.95, epochs: int = 1,
           clip: float | None = None, alpha: float = 0.0, lr: float = 0.01, critic_lr: float = 0.02, critic_steps: int = 10,
           scale: bool = True, centre: bool = True, every: int = 5, hidden: int = 32, share=None) -> dict:
    """Learn a dosing policy by treating patients in rounds: REINFORCE, with a critic, with PPO's clip, with an entropy bonus.

    🗣️ Plain: treat 20 patients, see which dose changes went better than expected, make those a little likelier, start again.
    💻 Developer: `model` is one simulator or a list of them (patient types; `share` gives their proportions, and only a
    model's `flag` input tells the policy which type it has). epochs=1, clip=None is REINFORCE; how="gae", epochs=10,
    clip=0.2 is PPO. centre=True takes the round's average credit away, a constant
    baseline; scale=True divides by the credit's spread in the round. Returns pi (checks, N, S, 3) per type under `tables`, patients seen, kl (rounds, N), the shift
    per round, and net. O(rounds · epochs · N · patients · T · hidden).
    🔬 Technical: ascent on E[L^CLIP + α H]; the critic is fitted by least squares to G_t after the credit is worked out, so
    the baseline never saw the round it judges. KL is E_old[ln π_old − ln π_new] over the round's states.

    Hand-derived: rounds=0 returns the untrained, near-uniform policy: every chance within 0.02 of 1/3 (tested).
    """
    models = model if isinstance(model, (list, tuple)) else [model]
    share = np.full(len(models), 1 / len(models)) if share is None else np.asarray(share, float)
    seeds = list(seeds)
    N, T = len(seeds), models[0]["shape"][0]
    actor, critic = PolicyNet(seeds, 3, hidden), PolicyNet([10_000 + s for s in seeds], 1, hidden)
    luck = [np.random.default_rng(20_000 + s) for s in seeds]
    z_all, row = np.stack([m["z"] for m in models]), np.arange(N)[:, None, None]
    look = lambda: np.stack([softmax(actor.forward(z)) for z in z_all])               # (types, N, S, 3)
    tables, seen, kls = [look()], [0], []
    for k in range(rounds):
        u = np.stack([g.random((patients, 2 * T + 2)) for g in luck])
        kind = np.minimum((u[..., -1:] >= share.cumsum()).sum(-1), len(models) - 1)    # (N, patients)
        tab = look()
        runs = [titration_play(m, p, u[..., :-1]) for m, p in zip(models, tab)]
        s, a, r = (np.stack([q[n] for q in runs])[kind, np.arange(N)[:, None], np.arange(patients)[None]] for n in ("s", "a", "r"))
        z = z_all[kind[..., None], s].reshape(N, -1, 4)
        old = tab[kind[..., None], row, s].reshape(N, -1, 3)
        v = critic.forward(z)[..., 0].reshape(s.shape) if how in ("baseline", "gae") else None
        w = credit(r, how, v, lam).reshape(N, -1)
        spread = w.std(1, keepdims=True) + 1e-8 if scale else 1.0
        w = (w - (w.mean(1, keepdims=True) if centre else 0.0)) / spread
        a = a.reshape(N, -1)
        p_old = np.take_along_axis(old, a[..., None], -1)[..., 0]
        for _ in range(epochs):
            pi = softmax(actor.forward(z))
            ratio = np.take_along_axis(pi, a[..., None], -1)[..., 0] / p_old
            push = clipped_objective(ratio, w, clip)[1] * ratio                        # ∇ρ = ρ ∇ln π
            actor.step(actor.backward(-logit_grad(pi, a, push, alpha) / a.shape[1]), lr)
        new = softmax(actor.forward(z))
        kls.append((old * (np.log(old + 1e-300) - np.log(new + 1e-300))).sum(-1).mean(1))
        if v is not None:
            y = credit(r, "to go").reshape(N, -1, 1)
            for _ in range(critic_steps):
                critic.step(critic.backward((critic.forward(z) - y) / y.shape[1]), critic_lr)
        if (k + 1) % every == 0:
            tables.append(look()); seen.append((k + 1) * patients)
    tables = np.stack(tables, 1)                                                      # (types, checks, N, S, 3)
    return {"pi": tables[0], "tables": tables, "patients": np.array(seen), "kl": np.array(kls), "net": actor, "critic": critic}


def sac_fit(model, seeds=range(10), rounds: int = 200, patients: int = 20, alpha: float = 0.1, updates: int = 20, batch: int = 128,
            lr: float = 0.003, critic_lr: float = 0.003, tau: float = 0.02, twin: bool = True, every: int = 5, hidden: int = 32) -> dict:
    """Soft actor-critic with three choices: learn scores for each dose change from every visit ever stored, and stay undecided on purpose.

    🗣️ Plain: keep every past patient in a logbook and reread pages at random; two critics score each choice and the lower
    score is believed; the policy earns a little for not being predictable.
    💻 Developer: after each round of patients, `updates` steps on random batches from the log. One pi table per check, as
    pg_fit. O(rounds · updates · N · batch · hidden) for the steps; the log is joined afresh each round, so copying
    grows as rounds². O(rounds · patients · T) memory.
    🔬 Technical: y = r + Σ_a′ π(a′|s′)[min_i Q̄_i(s′, a′) − α ln π(a′|s′)], zero after the last visit; the policy climbs
    Σ_a π(a|s)[min_i Q_i(s, a) − α ln π(a|s)], summed over the three choices rather than sampled; Q̄ is a moving average (τ).
    α is fixed, not tuned. The log holds older policies' visits: off-policy.

    Hand-derived: rounds=0 returns the untrained, near-uniform policy (tested).
    """
    seeds = list(seeds)
    N, T = len(seeds), model["shape"][0]
    actor = PolicyNet(seeds, 3, hidden)
    Q = [PolicyNet([10_000 * (j + 1) + s for s in seeds], 3, hidden) for j in range(2 if twin else 1)]
    slow = [[p.copy() for p in q.P] for q in Q]
    luck, z_all, row = [np.random.default_rng(20_000 + s) for s in seeds], model["z"], np.arange(N)[:, None]
    look = lambda: softmax(actor.forward(z_all))
    tables, seen, logs = [look()], [0], []
    S2 = lambda s, last: np.concatenate([s[..., 1:], 0 * last[..., None]], -1)
    for k in range(rounds):
        run = titration_play(model, look(), np.stack([g.random((patients, 2 * T + 1)) for g in luck]))
        more = np.ones(run["s"].shape)
        more[..., -1] = 0
        logs.append([q.reshape(N, -1) for q in (run["s"], run["a"], run["r"], S2(run["s"], run["last"]), more)])
        s, a, r, s2, go = (np.concatenate([g[j] for g in logs], 1) for j in range(5))
        for _ in range(updates):
            i = np.stack([g.integers(s.shape[1], size=batch) for g in luck])
            z, act, z2 = z_all[s[row, i]], a[row, i], z_all[s2[row, i]]
            p2 = softmax(actor.forward(z2))
            q2 = np.min([q.forward(z2, P) for q, P in zip(Q, slow)], 0)
            y = r[row, i] + go[row, i] * ((p2 * q2).sum(-1) + alpha * entropy(p2))
            for q, P in zip(Q, slow):
                f = q.forward(z)
                miss = np.take_along_axis(f, act[..., None], -1) - y[..., None]
                q.step(q.backward(np.eye(3)[act] * miss / batch), critic_lr)
                for old, new in zip(P, q.P):
                    old += tau * (new - old)
            best = np.min([q.forward(z) for q in Q], 0)
            pi = softmax(actor.forward(z))
            gain = best - alpha * np.log(pi + 1e-300)
            actor.step(actor.backward(-pi * (gain - (pi * gain).sum(-1, keepdims=True)) / batch), lr)
        if (k + 1) % every == 0:
            tables.append(look()); seen.append((k + 1) * patients)
    return {"pi": np.stack(tables), "patients": np.array(seen), "net": actor}
