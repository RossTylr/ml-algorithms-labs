"""shared.methods.offlinerl — learning a treatment plan from a fixed registry (module 21, Advanced, 21.06.02): a five-day
course of organ support laid over the admissions registry, with an exact answer key; plain Q-learning from the records;
conservative Q-learning (CQL, Kumar et al. 2020) and implicit Q-learning (IQL, Kostrikov et al. 2021); and weighted
importance sampling, the way a plan is judged from records alone.

Conventions. Severity s is a whole number 0 to 15; support a is a level 0 to 4; a stay is T = 5 daily choices, then the
patient leaves alive or dies. Scores, promises and α are in survivors per 100 patients. A plan is a table (T, Z) of levels, one per
day and recorded state; Z = 16, or 32 when the bedside sign is recorded (state = 16·sign + s). Ties go to the level more
patients were given, then to the lower level.

What differs from the papers: tables, not networks. Each day's table is solved exactly, last day first, so there is no
learning rate, replay or target copy, and nothing is extrapolated from one state to another."""
from __future__ import annotations

import numpy as np

__all__ = ["death_chance", "support_model", "registry_play", "tally", "offline_q", "cql_scores", "cql", "expectile", "iql",
           "commonest", "on_record", "plan_worth", "best_support", "wis"]

S, A, T = 16, 5, 5


def death_chance(age, comorbidity, severity) -> np.ndarray:
    """The admissions generator's own chance of dying, at any severity.

    🗣️ Plain: older, sicker, more long-term conditions: higher risk.
    💻 Developer: element-wise, broadcasts. The coefficients are those of `datasets.load_admissions` (ASSUMPTIONS.md).
    🔬 Technical: logistic(−6 + 0.04(age − 62) + 0.35·severity + 0.2·comorbidity).

    Hand-derived: age 62, no conditions, severity 10: logistic(−2.5) = 0.0759.
    """
    return 1 / (1 + np.exp(6.0 - 0.04 * (np.asarray(age) - 62) - 0.35 * np.asarray(severity) - 0.2 * np.asarray(comorbidity)))


def support_model(people, sign: float = 0.0, share: float = 0.0, gain: float = 1.0, miss: float = 0.5, noise: float = 1.0,
                  short: float = 1.0, spread: float = 0.7) -> dict:
    """Five days of organ support laid over the registry. Every number here except the death formula is an assumption.

    🗣️ Plain: each patient has a level of support that suits their severity. At that level they improve by one
    point a day; the further off the level, too little or too much, the worse the day. Clinicians aim a little low and vary.
    A `share` of patients carry a bedside sign: clinicians see it and give one level more; it adds `sign` points a day.
    💻 Developer: people is an admissions table (severity, age, comorbidity_count). Returns K (2, A, S, S), next severity
    by sign and level; treat (2, S, A), the clinicians' choices; start (S,), death (S,), share. O(A · S²).
    🔬 Technical: s′ = s − gain + miss·(a − s/3)² + sign·u + N(0, noise²), rounded to 0..15 (tails to the ends);
    clinicians: P(a|s, u) ∝ exp(−(a − s/3 + short − u)² / 2·spread²); u ~ Bernoulli(share), fixed for the stay.

    Hand-derived: severity 6 on level 2 (its need) moves by −1 on average; on level 0, by −1 + 0.5·4 = +1.
    """
    from math import erf, sqrt
    s, a, u = np.arange(S), np.arange(A), np.arange(2)
    mean = s - gain + miss * (a[:, None] - s / 3) ** 2 + sign * u[:, None, None]
    cut = np.concatenate([[-np.inf], s[:-1] + 0.5, [np.inf]])
    K = np.diff(np.vectorize(lambda v: 0.5 * (1 + erf(v / sqrt(2))))((cut - mean[..., None]) / noise), axis=-1)
    z = np.exp(-(a - s[:, None] / 3 + short - u[:, None, None]) ** 2 / (2 * spread**2))
    first = _first(people)
    death = np.array([death_chance(people["age"].values, people["comorbidity_count"].values, k).mean() for k in s])
    return {"K": K, "mean": mean, "treat": z / z.sum(-1, keepdims=True), "share": share, "death": death,
            "start": np.bincount(first, minlength=S) / len(first)}


def _first(people) -> np.ndarray:
    """Severity at admission as a whole number (halves go up)."""
    return np.floor(people["severity"].values + 0.5).astype(int)


def registry_play(model: dict, people, seed: int = 42) -> dict:
    """Send every admission in the table through five days of the clinicians' care and write down what happened.

    🗣️ Plain: this makes the registry: severity each morning, support given, alive or not at the end.
    💻 Developer: returns s (n, T + 1), a (n, T), alive (n,), u (n,), the bedside sign. O(n · T).
    🔬 Technical: a ~ treat(·|s, u), s′ ~ K_u,a(·|s); death ~ Bernoulli(death_chance) at the patient's own age and conditions.

    Hand-derived: the first column of s is the registry's severity to the nearest whole number.
    """
    r, n = np.random.default_rng(seed), len(people)
    s, a = np.empty((n, T + 1), int), np.empty((n, T), int)
    s[:, 0], u = _first(people), (r.random(n) < model["share"]).astype(int)
    pick = lambda p: np.minimum((p.cumsum(-1) < r.random(n)[:, None]).sum(-1), p.shape[-1] - 1)
    for t in range(T):
        a[:, t] = pick(model["treat"][u, s[:, t]])
        s[:, t + 1] = pick(model["K"][u, a[:, t], s[:, t]])
    risk = death_chance(people["age"].values, people["comorbidity_count"].values, s[:, T])
    return {"s": s, "a": a, "u": u, "alive": (r.random(n) >= risk).astype(int)}


def tally(log: dict, recorded: bool = False) -> dict:
    """Count the registry: who was given what, in which state, and what came next. All a learner may use.

    🗣️ Plain: a tally sheet, one line for each day, severity and level of support.
    💻 Developer: n (T, Z, A); go (T, Z, A, Z), counts of next states; alive (Z, A), survivors after the last choice.
    recorded=True adds the bedside sign to the state. O(n · T).
    🔬 Technical: sufficient statistics for the tabular Bellman backup.

    Hand-derived: n adds to patients × 5.
    """
    z = log["s"] + (S * log["u"][:, None] if recorded else 0)
    Z = 2 * S if recorded else S
    n, go, alive = np.zeros((T, Z, A)), np.zeros((T, Z, A, Z)), np.zeros((Z, A))
    for t in range(T):
        np.add.at(n[t], (z[:, t], log["a"][:, t]), 1)
        np.add.at(go[t], (z[:, t], log["a"][:, t], z[:, t + 1]), 1)
    np.add.at(alive, (z[:, T - 1], log["a"][:, T - 1]), log["alive"])
    return {"n": n, "go": go, "alive": alive, "first": n[0].sum(-1) / n[0].sum(), "average": 100.0 * log["alive"].mean()}


def _backup(d, t, V):
    """Average outcome per (state, level) on day t: survivors on the last day, else V at the next state. nan if untried."""
    total = 100.0 * d["alive"] if t == T - 1 else d["go"][t] @ V
    with np.errstate(invalid="ignore", divide="ignore"):
        return total / d["n"][t]


def _choose(Q, n) -> np.ndarray:
    """Highest score per state; ties to the level more patients had. States with no patients copy the nearest state's level."""
    Q = np.where(np.isfinite(Q), Q, -np.inf)
    top = Q >= Q.max(-1, keepdims=True) - 1e-9
    pick = np.argmax(np.where(top, n, -1), -1)
    seen = np.flatnonzero(n.sum(-1) > 0)
    same = lambda z: seen[seen // S == z // S] if (seen // S == z // S).any() else seen
    return np.array([pick[z] if n[z].sum() else pick[min(same(z), key=lambda k: abs(k - z))] for z in range(len(n))])


def _solve(d, score) -> dict:
    """Last day first. score(t, y, n) gives (what to rank levels by, V, table of scores) for one day."""
    plan, V, Q = np.zeros(d["n"].shape[:2], int), np.zeros(d["n"].shape[1]), np.zeros(d["n"].shape)
    for t in range(T - 1, -1, -1):
        n = d["n"][t]
        rank, V, Q[t] = score(t, _backup(d, t, V), n)
        plan[t], V = _choose(rank, n), np.where(n.sum(-1) > 0, V, 0.0)
    return {"plan": plan, "Q": Q, "believes": float(d["first"] @ V)}


def offline_q(d: dict, untried: float | None = None, least: int = 1) -> dict:
    """Plain Q-learning from the records: score each level by how its patients did, then take the highest score.

    🗣️ Plain: whichever treatment did best on paper wins, however few patients had it.
    💻 Developer: returns plan (T, Z), Q (T, Z, A) and believes, the survival its own scores promise. untried is the score of
    a level nobody in that state had; None leaves such levels out. least leaves out levels with fewer patients (if a state
    has none that reach it, its commonest level is kept). O(T · Z² · A).
    🔬 Technical: Q_t = mean of V_{t+1}(s′) over the patients in the cell, V_t = max_a Q_t: the fixed point of fitted Q
    iteration on the empirical transitions.

    Hand-derived: 5 of 6, 2 of 3 and 1 of 1 alive score 83.3, 66.7 and 100: the level one patient had is chosen.
    """
    def score(t, y, n):
        ok = (n >= least) | (n == n.max(-1, keepdims=True)) & (n > 0)
        Q = np.where(ok, y, -np.inf)
        if untried is not None:
            Q = np.where(n == 0, untried, Q)
        return Q, Q.max(-1), Q
    return _solve(d, score)


def cql_scores(y, n, alpha: float, tol: float = 1e-8) -> np.ndarray:
    """Conservative scores for one day: pull down what is rare in the records, lift what is common.

    🗣️ Plain: a treatment with few patients behind it has marks taken off; one with many gains a few.
    💻 Developer: y, n (Z, A); Newton's method with step halving, all states at once. Untried levels return −inf, the limit
    of the minimiser. O(steps · Z · A³).
    🔬 Technical: per state, min_Q α[log Σ_a exp Q(a) − Σ_a p(a)Q(a)] + ½ Σ_a p(a)(Q(a) − y(a))², p the recorded shares.
    At the minimum Q(a) = y(a) − α(μ(a)/p(a) − 1), μ = softmax(Q). Strictly convex on the tried levels.

    Hand-derived: shares (0.5, 0.5) and equal outcomes y give Q = y, for any α; the penalties p·(Q − y) always add to 0.
    """
    n = np.asarray(n, float)
    seen = n > 0
    p = n / np.maximum(n.sum(-1, keepdims=True), 1)
    y = np.where(seen, y, 0.0)

    def loss(Q):
        top = np.where(seen, Q, -np.inf).max(-1, keepdims=True, initial=-1e300)
        w = np.where(seen, np.exp(np.minimum(Q - top, 0)), 0.0)
        tot = np.maximum(w.sum(-1, keepdims=True), 1e-300)
        f = alpha * (top[..., 0] + np.log(tot[..., 0]) - (p * Q).sum(-1)) + 0.5 * (p * (Q - y) ** 2).sum(-1)
        return np.where(seen.any(-1), f, 0.0), w / tot

    Q = y.copy()
    f, mu = loss(Q)
    for _ in range(100):
        g = alpha * (mu - p) + p * (Q - y)
        if np.abs(g).max() < tol:
            break
        H = alpha * (np.einsum("za,ab->zab", mu, np.eye(n.shape[-1])) - mu[:, :, None] * mu[:, None]) + np.einsum("za,ab->zab", p + ~seen, np.eye(n.shape[-1]))
        step, rate = np.linalg.solve(H, g[..., None])[..., 0], np.ones(len(Q))
        for _ in range(60):
            new, m2 = loss(Q - rate[:, None] * step)
            bad = new > f - 1e-4 * rate * (g * step).sum(-1) + 1e-12 * (1 + np.abs(f))
            if not bad.any():
                break
            rate = np.where(bad, rate / 2, rate)
        Q, f, mu = Q - rate[:, None] * step, new, m2
    return np.where(seen, Q, -np.inf)


def cql(d: dict, alpha: float = 1.0) -> dict:
    """Conservative Q-learning on the tally.

    🗣️ Plain: be sceptical of any treatment the records hardly mention.
    💻 Developer: `cql_scores` on each day, last day first; plan is the highest score, V its value. alpha = 0 is plain
    Q-learning on the tried levels. O(T) calls to cql_scores.
    🔬 Technical: CQL(H) with the optimality backup V = max_a Q (Kumar et al. 2020, eq. 4), α in survivors per 100.

    Hand-derived: alpha = 0 returns the scores of `offline_q(d)`.
    """
    def score(t, y, n):
        Q = cql_scores(y, n, alpha) if alpha else np.where(n > 0, y, -np.inf)
        return Q, Q.max(-1), Q
    return _solve(d, score)


def expectile(y, n, tau: float) -> np.ndarray:
    """A lopsided average: shortfalls from above count tau, from below 1 − tau.

    🗣️ Plain: at 0.5 it is the ordinary average; nearer 1 it leans towards the best results on record.
    💻 Developer: y, n (Z, A), n the weights; exact, by trying each gap between sorted scores. O(Z · A log A).
    🔬 Technical: argmin_v Σ_a n(a)·|tau − 1[y(a) < v]|·(y(a) − v)².

    Hand-derived: 6 at 500/6, 3 at 200/3, 1 at 100, tau 0.7: 0.7·(600 − 7v) = 0.9v − 60, so v = 480/5.8 = 82.76.
    """
    n = np.asarray(n, float)
    y = np.where(n > 0, y, 0.0)
    order = np.argsort(y, -1)
    y, n = np.take_along_axis(y, order, -1), np.take_along_axis(n, order, -1)
    out = np.zeros(len(y))
    for k in range(y.shape[-1]):                                       # v just above y[k]: the first k + 1 lie below it
        w = n * np.where(np.arange(y.shape[-1]) <= k, 1 - tau, tau)
        v = (w * y).sum(-1) / np.maximum(w.sum(-1), 1e-300)
        above = y[:, k + 1] if k + 1 < y.shape[-1] else np.inf
        out = np.where((v >= y[:, k] - 1e-12) & (v <= above + 1e-12), v, out)
    return out


def iql(d: dict, tau: float = 0.7, beta: float = 0.1) -> dict:
    """Implicit Q-learning on the tally: never scores a level nobody had.

    🗣️ Plain: judge each state by the better results on record, then lean the clinicians' own habits towards what did
    better than that.
    💻 Developer: Q = average outcome, V = `expectile`(Q); plan is the likeliest level of n·exp(beta·(Q − V)). beta = 0
    copies the commonest level. `believes` is what the records predict for that plan (`on_record`); `bar` is the average V on
    day 1, which is set by tau and is no forecast for the plan. O(T · Z² · A).
    🔬 Technical: Kostrikov et al. 2021: V by expectile regression, Q by squared error to V(s′), then advantage-weighted
    regression, π ∝ π_b·exp(β(Q − V)); the plan here is that policy's mode.

    Hand-derived: with V = 82.76 and β = 0.1 the weights are 6e^0.057 = 6.35, 3e^−1.609 = 0.60 and 1e^1.724 = 5.61.
    """
    def score(t, y, n):
        V = expectile(y, n, tau)
        w = np.where(n > 0, np.log(np.maximum(n, 1)) + beta * (np.nan_to_num(y) - V[:, None]), -np.inf)
        return w, V, np.where(n > 0, y, -np.inf)
    out = _solve(d, score)
    return {**out, "bar": out["believes"], "believes": on_record(d, out["plan"])}


def commonest(d: dict) -> np.ndarray:
    """The plan that copies the level most patients in each state were given.

    🗣️ Plain: do what is usually done.
    💻 Developer: (T, Z), arg-max of the counts. O(T · Z · A).
    🔬 Technical: the mode of the estimated behaviour policy.

    Hand-derived: counts 6, 3, 1 give the first level.
    """
    return np.stack([_choose(n, n) for n in d["n"]])


def on_record(d: dict, plan) -> float:
    """What the records themselves predict for a plan, on the registry it was learnt from.

    🗣️ Plain: follow the plan through the tally sheet, using how the patients treated that way did.
    💻 Developer: plan (T, Z). Raises ValueError if the plan gives a level nobody in that state had. For plain Q-learning on
    the tried levels it equals `believes`. O(T · Z²).
    🔬 Technical: policy evaluation on the empirical transitions, V_t(s) = Ê[V_{t+1}(s′) | s, plan_t(s)], averaged over the
    recorded first states. Biased upward when the plan was chosen on the same records.

    Hand-derived: 5 of 6 alive on the level the plan gives on the last day, and no change of state before it, give 83.3.
    """
    V, z = np.zeros(d["n"].shape[1]), np.arange(d["n"].shape[1])
    for t in range(T - 1, -1, -1):
        seen = d["n"][t].sum(-1) > 0
        if (d["n"][t][z, plan[t]][seen] == 0).any():
            raise ValueError("the plan gives a level nobody in that state had")
        V = np.where(seen, _backup(d, t, V)[z, plan[t]], 0.0)
    return float(d["first"] @ V)


def _policy(plan) -> np.ndarray:
    """A plan (T, S), (T, 2S) or chances (2, S, A), as chances (T, 2, S, A)."""
    plan = np.asarray(plan)
    if plan.ndim == 3:
        return np.broadcast_to(plan, (T,) + plan.shape)
    return np.eye(A)[plan.reshape(T, 2, S) if plan.shape[1] == 2 * S else np.repeat(plan[:, None], 2, 1)]


def plan_worth(model: dict, plan) -> dict:
    """The answer key: survival under a plan, exactly, from the simulator's own rules.

    🗣️ Plain: what would really happen if every patient were treated this way.
    💻 Developer: plan (T, S), (T, 2S) or the clinicians' chances model["treat"]. Returns survival, by_start (S,) by
    severity at admission, and visits (T, 2, S), where patients on the plan go. O(T · A · S²).
    🔬 Technical: backward policy evaluation, then forward occupancy, averaged over the bedside sign.

    Hand-derived: survival equals 100 × Σ end × (1 − death).
    """
    P, w = _policy(plan), np.array([1 - model["share"], model["share"]])
    V = np.tile(1 - model["death"], (2, 1))
    for t in range(T - 1, -1, -1):
        V = np.einsum("usa,uasx,ux->us", P[t], model["K"], V)
    mu, visits = w[:, None] * model["start"], []
    for t in range(T):
        visits.append(mu)
        mu = np.einsum("us,usa,uasx->ux", mu, P[t], model["K"])
    return {"survival": 100 * float(w @ V @ model["start"]), "by_start": 100 * (w @ V), "visits": np.array(visits), "end": mu}


def best_support(model: dict) -> np.ndarray:
    """The best plan there is, with the bedside sign known, by working backwards through the simulator's own rules.

    🗣️ Plain: the answer no registry holder can see.
    💻 Developer: (T, 2S). O(T · A · S²). With sign = 0 both halves are the same.
    🔬 Technical: backward induction on the true model.

    Hand-derived: on the last day at severity 6 it gives level 2, the level that moves severity down most.
    """
    V, plan = np.tile(1 - model["death"], (2, 1)), np.zeros((T, 2, S), int)
    for t in range(T - 1, -1, -1):
        Q = np.einsum("uasx,ux->usa", model["K"], V).round(12)
        plan[t], V = Q.argmax(-1), Q.max(-1)
    return plan.reshape(T, -1)


def wis(log: dict, plan, recorded: bool = False) -> dict:
    """Judge a plan from records alone: average over the patients who happened to be treated as it says, reweighted.

    🗣️ Plain: look up the patients whose five days match the plan, and count unusual matches for more.
    💻 Developer: the clinicians' shares are estimated from the same log. Returns estimate, matched (patients who match on
    all five days) and effective, the number of equally weighted patients the average is worth. O(n · T).
    🔬 Technical: weighted importance sampling: w_i = Π_t 1[a_t = plan(s_t)] / p̂(a_t|s_t), estimate Σ w·alive / Σ w,
    effective size (Σ w)² / Σ w². Consistent if the recorded state holds everything that drove both choice and outcome.

    Hand-derived: matched weights 1, 1, 2 with two alive and the third dead give 50 and an effective size 16/6 = 2.67.
    """
    n = tally(log, recorded)["n"]
    z = log["s"][:, :T] + (S * log["u"][:, None] if recorded else 0)
    day = np.arange(T)
    share = n[day, z, log["a"]] / n[day, z].sum(-1)
    w = np.prod((log["a"] == np.asarray(plan)[day, z]) / share, axis=1)
    if w.sum() == 0:
        return {"estimate": np.nan, "matched": 0, "effective": 0.0}
    return {"estimate": float(100 * (w @ log["alive"]) / w.sum()), "matched": int((w > 0).sum()), "effective": float(w.sum() ** 2 / (w @ w))}
