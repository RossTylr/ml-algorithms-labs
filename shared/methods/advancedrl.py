"""shared.methods.advancedrl — three extensions of reinforcement learning on the evacuation grid (module 21, Advanced,
21.06.01): sub-goals (options) learnt inside a route, a commander's points recovered from demonstrated runs (maximum
causal entropy inverse reinforcement learning), and two teams learning one shared task.

Conventions. Squares, moves, ties and ε-greedy are those of shared.methods.td: cell = row·cols + col, moves 0–3 up, down,
left, right, ties to the first within 1e-9, no discount. In the two-team model a team's place is its cell, or C = rows·cols
once it has been hit and is out; `left` is a bit mask of the casualties nobody has reached yet.
"""
from __future__ import annotations

import random

import numpy as np

from . import mdp
from .td import _best

__all__ = ["options_q", "exact_leg", "legs_route", "evac_features", "soft_plan", "demonstrate", "feature_totals",
           "maxent_irl", "points_lost", "clone_moves",
           "two_team_model",
           "team_step", "team_best", "team_learn", "team_value"]


# ── sub-goals ───────────────────────────────────────────────────────────────────────────────────────────────────────
def options_q(spec: dict, targets, episodes: int, alpha: float, epsilon: float, seed: int = 0, chain: bool = True,
              share: bool = True, bonus: float = 1.0, checkpoints=()) -> dict:
    """Learn a route in legs: one table of moves for each sub-goal, and a planner that chooses which sub-goal comes next.

    🗣️ Plain: instead of one long instruction, "get to Role 2", the crew learns short ones, "get to Role 1", "get to
    Role 2", and a planner says which to follow next. A crew may also learn about every leg from every step it takes,
    whichever leg it was on.
    💻 Developer: targets: list of cells, the last the goal. Tables q[g] (C, 4), one per target, and top[(cell, flag)][g]
    for the planner. A leg runs, ε-greedy on q[g], until its target or the end of the run. Every step updates q[g] for
    the leg being followed (share=False) or for all legs (share=True). chain=True: the planner has no choice, targets are
    taken in order; else it is ε-greedy over all targets but the one just reached. Leg pay = step, terrain and hit; plus
    `bonus` on reaching a sub-goal, the goal's own reward on reaching the goal. Returns q, top, and routes, the greedy
    route (list of states of mdp.evac_model) at each of `checkpoints`. O(steps × targets).
    🔬 Technical: each leg is an option (Sutton, Precup and Singh 1999): initiation set all cells, a deterministic
    termination at its target, an internal policy learnt from a pseudo-reward by one-step Q-learning (off-policy for
    all options when shared). The planner's update is SMDP Q-learning, U(s, g) ← U(s, g) + α[R_leg + max_g' U(s', g') −
    U(s, g)], R_leg the run's own reward summed over the leg. The best that can be reached is the recursively optimal
    policy given the bonuses, which need not be optimal overall.

    Hand-derived: the top row of a 3 × 3 grid: P, Role 1, Role 2; targets Role 1 then Role 2, α = 1, bonus 1. Once each leg
    has been walked, q[Role 1][P, right] = −0.04 + 1 = 0.96 and q[Role 2][Role 1, right] = 0.96, and the route is P,
    Role 1, Role 2 (states 0, 10, 11: nine cells to a layer).
    """
    from shared.rl import EvacGrid

    env, rnd = EvacGrid(spec, seed=seed), random.Random(seed)
    C, goal = env.n * env.n, tuple(spec["goal"])
    G, tcell = len(targets), [r * env.n + c for r, c in targets]
    q = [[[0.0] * 4 for _ in range(C)] for _ in range(G)]
    top, model, routes, marks = {}, mdp.evac_model(spec), [], set(int(c) for c in checkpoints)

    def menu(cell):
        return [g for g in range(G) if tcell[g] != cell]

    def pick(cell, flag, explore=True):
        opts, u = menu(cell), top.setdefault((cell, flag), [0.0] * G)
        if explore and rnd.random() < epsilon:
            return opts[rnd.randrange(len(opts))]
        return opts[_best([u[g] for g in opts])]

    for k in range(episodes):
        env.reset()
        s, done, leg = env.state(), False, 0
        g = 0 if chain else pick(s, 0)
        begin, paid = (s, 0), 0.0
        while not done:
            a = rnd.randrange(4) if rnd.random() < epsilon else _best(q[g][s])
            was = env.stabilised
            _, r, done, info = env.step(a)
            s2, at_goal = env.state(), env.pos == goal and not info.get("hit")
            paid += r
            base = r - (spec["role1_reward"] if env.stabilised and not was else 0.0) - (spec["goal_reward"] if at_goal else 0.0)
            for j in (range(G) if share else (g,)):
                if tcell[j] == s:
                    continue                                           # this leg would already have ended here
                there = s2 == tcell[j] and not info.get("hit")
                pay = base + ((spec["goal_reward"] if targets[j] == goal else bonus) if there else 0.0)
                q[j][s][a] += alpha * (pay + (0.0 if there or done else max(q[j][s2])) - q[j][s][a])
            s = s2
            if done or s == tcell[g]:                                  # the leg is over
                if not chain:
                    u, now = top[begin], (s, int(env.stabilised))
                    ahead = 0.0 if done else max(top.setdefault(now, [0.0] * G)[j] for j in menu(s))
                    u[g] += alpha * (paid + ahead - u[g])
                if not done:
                    leg += 1
                    g = leg if chain else pick(s, int(env.stabilised))
                    begin, paid = (s, int(env.stabilised)), 0.0
        if k + 1 in marks:
            nxt = None if chain else lambda cell, flag: pick(cell, flag, explore=False)
            routes.append(legs_route(model, [mdp.greedy(np.array(t)) for t in q], tcell, spec["clock_limit"], nxt))
    return {"q": np.array(q), "top": top, "routes": routes}


def exact_leg(spec: dict, target, bonus: float) -> np.ndarray:
    """The best moves for one leg, worked out from the simulator's own rules: get to `target`, which pays `bonus`.

    🗣️ Plain: the plan for one leg if the crew knew every risk, and cared about nothing beyond the end of that leg.
    💻 Developer: evac_model with the goal moved to target, its reward set to bonus and no Role 1; value iteration;
    returns the moves (C,). O(sweeps·C²).
    🔬 Technical: the optimal internal policy of the option for that pseudo-reward. A leg that undervalues its end
    undervalues being alive there: a hit costs 1 plus the value still ahead, and `bonus` is all that is ahead of a leg.

    Hand-derived: the 2 × 3 grid of mdp (threat on (0, 1), slow on (1, 1), goal (1, 2)), target the goal: bonus 1 goes down
    first (0.80 against 0.688).
    """
    m = mdp.evac_model({**spec, "goal": tuple(target), "role1": None, "goal_reward": bonus}, stabilised=False)
    return mdp.value_iteration(m["P"], m["R"])["plan"]


def legs_route(model: dict, plans, targets, horizon: int, choose=None) -> list:
    """The states a plan in legs visits when nothing hits: follow one leg's moves to its target, then the next.

    🗣️ Plain: trace the legs on the map, one after the other, until Role 2 or until time is up.
    💻 Developer: plans[g] (C,) and targets[g] (cell number); legs in order, or as choose(cell, flag) → g says; returns
    states of mdp.evac_model, as mdp.route does, for mdp.route_value to score. O(horizon).
    🔬 Technical: the path of the deterministic successor map under the call-and-return hierarchical policy,
    conditioned on no hit.

    Hand-derived: the 1 × 3 strip with Role 1 in the middle, both legs "right": states 0, 4, 5.
    """
    C = model["shape"][0] * model["shape"][1]
    s = model["start"]
    out, leg = [s], 0
    g = 0 if choose is None else choose(s % C, s // C)
    for _ in range(horizon):
        if model["terminal"][s]:
            break
        if s % C == targets[g]:
            leg += 1
            g = leg if choose is None else choose(s % C, s // C)
        s = int(model["next"][s, plans[g][s % C]])
        out.append(s)
    return out


# ── a commander's points ────────────────────────────────────────────────────────────────────────────────────────────
def evac_features(spec: dict) -> dict:
    """Split each move's pay into what it is paid for, so that a commander's prices can be put in or read back.

    🗣️ Plain: for every move, tick what it involves: a move, slow going, entering fire, reaching Role 1, reaching
    Role 2. A commander's points are one price for each tick.
    💻 Developer: returns the mdp.evac_model dict with phi (S, 4, 5) added, columns step, slow, fire, Role 1, Role 2, so
    that R = phi @ w. phi @ (−0.04, −0.08, −0.1, 0.3, 1) is evac_model's own R at threat_risk 0.1. O(S).
    🔬 Technical: linear reward R_w(s, a) = w·φ(s, a), φ the expected feature of the step: indicators for step, slow and
    fire, and (1 − q) times the indicators of a first arrival at Role 1 and of the goal.

    Hand-derived: the 2 × 3 grid of mdp: right from the start is (1, 0, 1, 0, 0); down from (0, 2) is (1, 0, 0, 0, 1).
    """
    m = mdp.evac_model(spec)
    S, C = len(m["R"]), m["shape"][0] * m["shape"][1]
    phi, live = np.zeros((S, 4, 5)), ~m["terminal"]
    cell = m["next"] % C
    phi[live, :, 0] = 1
    phi[live, :, 1] = np.ravel(spec["terrain"])[cell[live]]
    phi[live, :, 2] = np.ravel(spec["threat"])[cell[live]]
    first = (m["layer"][m["next"]] == 1) & (m["layer"] == 0)[:, None]
    phi[..., 3] = np.where(live[:, None] & first, 1 - m["hit"], 0)
    phi[..., 4] = m["arrive"]
    return {**m, "phi": phi}


def soft_plan(model: dict, w, horizon: int, tau: float = 1.0) -> dict:
    """How a commander who prefers better moves, but not infallibly, would move: worse moves are chosen less often.

    🗣️ Plain: a commander with prices in mind usually takes the best way, sometimes one nearly as good, and rarely a bad
    one. tau says how far short of the best a move can fall and still be chosen now and then.
    💻 Developer: backwards over the clock: Q = phi @ w + P V; V = tau·log Σ_a exp(Q / tau); pi = exp((Q − V) / tau).
    Returns pi (T, S, 4), row t after t moves, and V (S,) with the whole clock left. O(T·S·4).
    🔬 Technical: the maximum causal entropy policy (Ziebart, Bagnell and Dey 2010) for reward R_w and temperature τ.
    Only w / τ can be read from its choices. Each step alive also earns up to τ log 4 of entropy.

    Hand-derived: one move left and all prices 0: every move has chance 0.25 and V = tau·log 4. In the 2 × 3 grid from
    (0, 2), one move left, w = (0, 0, 0, 0, 1), tau = 1/ln 3: down is three times as likely as each other move, 0.5.
    """
    S = len(model["R"])
    r, V, pi = model["phi"] @ np.asarray(w, float), np.zeros(S), np.zeros((horizon, S, 4))
    go, nxt = 1 - model["hit"] - model["arrive"], model["next"].clip(0)
    go = np.where(model["terminal"][:, None], 0.0, go)
    for t in reversed(range(horizon)):
        Q = r + go * V[nxt]
        top = Q.max(1)
        V = top + tau * np.log(np.exp((Q - top[:, None]) / tau).sum(1))
        pi[t] = np.exp((Q - V[:, None]) / tau)
    return {"pi": pi, "V": V}


def demonstrate(model: dict, pi, runs: int, seed: int = 0) -> dict:
    """Let a commander run the route: each move drawn from pi, each fire square from its risk.

    🗣️ Plain: watch the commander take so many casualties through, and write down every square and every move.
    💻 Developer: pi (T, S, 4). Returns moves (T, S, 4), counts of each choice, runs, and routes (list of state lists).
    O(runs × T).
    🔬 Technical: independent draws from the Markov chain under pi and the true hit risk.

    Hand-derived: the 1 × 3 strip (no fire) with a pi that always goes right: two runs give moves[0, 0, right] = 2 and
    moves[1, 1, right] = 2, and nothing else.
    """
    rng, counts, routes = np.random.RandomState(seed), np.zeros_like(np.asarray(pi)), []
    cum = np.cumsum(pi, -1)
    for _ in range(runs):
        s, path = model["start"], [model["start"]]
        for t in range(len(pi)):
            a = min(int((rng.random_sample() > cum[t, s]).sum()), 3)
            counts[t, s, a] += 1
            out = rng.random_sample() < model["hit"][s, a]
            s = int(model["next"][s, a])
            path.append(s)
            if out or model["terminal"][s]:
                break
        routes.append(path)
    return {"moves": counts, "runs": runs, "routes": routes}


def feature_totals(model: dict, pi) -> np.ndarray:
    """What an average run under pi adds up to: moves made, slow squares, entries into fire, Role 1, Role 2.

    🗣️ Plain: run the plan many times on paper and total the ticks per run.
    💻 Developer: pushes the chance of being in each state forward through pi (T, S, 4); returns (5,). O(T·S·4).
    🔬 Technical: E_π[Σ_t φ(s_t, a_t)], exact under the known dynamics.

    Hand-derived: the 2 × 3 grid, down, right, right: (3, 1, 0, 0, 1).
    """
    d, total = np.zeros(len(model["R"])), np.zeros(5)
    d[model["start"]] = 1
    go = np.where(model["terminal"][:, None], 0.0, 1 - model["hit"] - model["arrive"])
    nxt = model["next"].clip(0).ravel()
    for p in pi:
        x = d[:, None] * p
        total += np.einsum("sa,saf->f", x, model["phi"])
        d = np.bincount(nxt, (x * go).ravel(), minlength=len(d))
    return total


def maxent_irl(demos, horizon: int, ridge: float = 1e-4, signs: bool = True, w0=None) -> dict:
    """Read a commander's prices back from what they did: the prices under which the watched moves are most likely.

    🗣️ Plain: guess prices, work out how a commander with those prices would move, compare its totals (moves, slow
    squares, entries into fire) with the totals watched, and shift the prices until the two agree.
    💻 Developer: demos: list of (model, moves), one per ground, moves (T, S, 4) from demonstrate; minimises −mean
    log-likelihood + ridge·|w|²/2 by L-BFGS, gradient by one backward and one forward pass per ground and step. signs:
    moves, slow squares and fire may only cost, Role 1 and Role 2 only pay (at most 0, at least 0). Returns w (5,), in units of the commander's tau, converged, and gap = watched minus fitted feature totals, averaged over
    runs. O(iterations·grounds·T·S·4).
    🔬 Technical: L(w) = Σ_g (n_g / n)[V_w(s_0; g) − w·f̂_g] (the dual of maximum causal entropy; convex), ∇L = mean
    fitted minus mean watched feature totals (Ziebart et al. 2008, 2010). The dynamics and hit risks are taken as known.
    Prices are recovered only relative to τ, and only for features on which the choices offered differ; where they
    hardly differ the ridge, not the data, sets the answer.

    Hand-derived: with ridge 0 and no price held at 0, the fitted commander's totals equal the watched ones. The 2 × 3 grid, one move from
    (0, 2), watched to go down 3 times in 6 and once each other way: the down price is ln 3 above the others.
    """
    from scipy.optimize import minimize

    runs = np.array([m[0].sum() for _, m in demos], float)
    share = runs / runs.sum()
    fhat = [np.einsum("tsa,saf->f", m, g["phi"]) / n for (g, m), n in zip(demos, runs)]

    def loss(w):
        value, grad = ridge * w @ w / 2, ridge * w
        for (g, _), c, f in zip(demos, share, fhat):
            o = soft_plan(g, w, horizon)
            value, grad = value + c * (o["V"][g["start"]] - w @ f), grad + c * (feature_totals(g, o["pi"]) - f)
        return value, grad

    o = minimize(loss, np.array([-1.0, -1.0, -1.0, 1.0, 10.0]) if w0 is None else np.asarray(w0, float), jac=True,
                 method="L-BFGS-B", bounds=[(None, 0)] * 3 + [(0, None)] * 2 if signs else None, options={"maxiter": 2000, "maxfun": 4000, "ftol": 1e-13, "gtol": 1e-7})
    return {"w": o.x, "converged": bool(o.success), "gap": -(o.jac - ridge * o.x)}


def points_lost(model: dict, w, his, horizon: int) -> float:
    """What it costs a commander, in his own points, to be handed the best plan for somebody else's prices.

    🗣️ Plain: plan with the prices we think he has, then mark that plan with the prices he really has, against the best
    plan he could have had.
    💻 Developer: backward_induction for w and for his; the first plan is scored under `his` by policy_evaluation. Zero
    or more. O(T·S²·4).
    🔬 Technical: the regret V*_his(s_0) − V^{π_w}_his(s_0), π_w greedy for w under the clock (ties: up, down, left,
    right); the learnt-reward loss of Ng and Russell (2000).

    Hand-derived: the 2 × 3 grid with his fire price −0.1: planning with a slow-square price of −0.5 goes along the
    top, worth 0.688 to him, against 0.80 below: 0.112 lost.
    """
    his, s0 = np.asarray(his, float), model["start"]
    top = mdp.backward_induction(model["P"], model["phi"] @ his, horizon)["V"][-1, s0]
    plan = mdp.backward_induction(model["P"], model["phi"] @ np.asarray(w, float), horizon)["plan"]
    return float(top - mdp.policy_evaluation(model["P"], model["phi"] @ his, plan, horizon=horizon)[s0])


def clone_moves(moves) -> np.ndarray:
    """The rival with no idea of why: in each square, copy the move he made there most often.

    🗣️ Plain: "at the crossroads he always went left, so go left". In a square he never stood in there is nothing to
    copy, so any of the four moves is as likely.
    💻 Developer: moves (T, S, 4) from demonstrate, S = 2·C; adds up the clock and the two layers; returns chances
    (T, S, 4), ties shared equally. O(T·S).
    🔬 Technical: behavioural cloning with a tabular argmax policy per cell, uniform off the demonstrated support.

    Hand-derived: one square, watched to go right twice and down once: right with chance 1; the square never visited:
    0.25 each.
    """
    moves = np.asarray(moves, float)
    c = moves.sum(0)
    C = len(c) // 2
    c = c[:C] + c[C:]
    c = (c == c.max(1, keepdims=True)).astype(float)
    c /= c.sum(1, keepdims=True)
    return np.broadcast_to(np.concatenate([c, c]), moves.shape)


# ── two teams ───────────────────────────────────────────────────────────────────────────────────────────────────────
def two_team_model(spec: dict, bases, casualties, pay: float = 1.0) -> dict:
    """Two teams, two casualties, one shared score: each move costs, fire can put a team out, and the first team to
    reach a casualty earns its pay for both.

    🗣️ Plain: two crews leave their base to reach two casualties. Both lose points for time and for being hit; it does
    not matter which crew reaches which casualty, only that each is reached once.
    💻 Developer: squares, costs and hit risk from load_evac's spec; bases two cells, casualties two cells. Returns
    cost (C + 1, 4), to (C + 1, 4), risk (C + 1, 4), collect (C + 1,) bit of the casualty there, start, C, pay, clock.
    Place C is "out": it costs nothing and never moves. O(C).
    🔬 Technical: a cooperative stochastic game (a multi-agent MDP; Boutilier 1996) with joint state (place 1, place 2,
    left), at most (C + 1)²·4 states, 16 joint moves and a common reward. It ends when nobody is left waiting, both
    teams are out, or the clock stops it.

    Hand-derived: on a 1 × 3 strip with bases in the middle and a casualty at each end, right costs 0.04 and leads to
    cell 2, whose bit is 2.
    """
    n_r, n_c = np.shape(spec["terrain"])
    C = n_r * n_c
    cost, to, risk = np.zeros((C + 1, 4)), np.full((C + 1, 4), C), np.zeros((C + 1, 4))
    for r in range(n_r):
        for c in range(n_c):
            for a, (dr, dc) in enumerate(mdp.ACTIONS):
                x, y = min(max(r + dr, 0), n_r - 1), min(max(c + dc, 0), n_c - 1)
                i = r * n_c + c
                cost[i, a] = spec["step_cost"] + spec["terrain_cost"] * spec["terrain"][x, y]
                to[i, a], risk[i, a] = x * n_c + y, spec["threat_risk"] * spec["threat"][x, y]
    collect = np.zeros(C + 1, int)
    for b, (r, c) in enumerate(casualties):
        collect[r * n_c + c] = 1 << b
    return {"cost": cost, "to": to, "risk": risk, "collect": collect, "C": C, "pay": float(pay), "cols": n_c,
            "start": (bases[0][0] * n_c + bases[0][1], bases[1][0] * n_c + bases[1][1], 3), "clock": spec["clock_limit"]}


def team_step(model: dict, state, moves) -> list:
    """Everything one joint move can lead to, with its chance and the points it pays.

    🗣️ Plain: both crews move at once; list the ways it can turn out: neither hit, one hit, or both.
    💻 Developer: state (place 1, place 2, left), moves (a1, a2). Returns [(chance, points, next state, ended)], at
    most 4 outcomes. O(1).
    🔬 Technical: the joint transition kernel; hits are independent given the moves, and a hit pays −1, puts the team
    out, and collects nothing.

    Hand-derived: the strip above, left and right at once: −0.08 + 2 = 1.92 with chance 1, nobody left, ended. Both
    right: −0.08 + 1 = 0.92, one left.
    """
    out, (p1, p2, left) = [], state
    a1, a2 = moves
    r1, r2 = model["risk"][p1, a1], model["risk"][p2, a2]
    base = model["cost"][p1, a1] + model["cost"][p2, a2]
    for h1 in (False, True):
        for h2 in (False, True):
            chance = (r1 if h1 else 1 - r1) * (r2 if h2 else 1 - r2)
            if chance == 0:
                continue
            n1, n2 = (model["C"] if h else int(model["to"][p, a]) for h, p, a in ((h1, p1, a1), (h2, p2, a2)))
            got = left & (int(model["collect"][n1]) | int(model["collect"][n2]))
            rest = left & ~got
            points = base + mdp.HIT * (h1 + h2) + model["pay"] * bin(got).count("1")
            out.append((float(chance), float(points), (n1, n2, rest), rest == 0 or (n1 == model["C"] and n2 == model["C"])))
    return out


def team_best(model: dict, teams: int = 2) -> dict:
    """The best two teams can do when one planner moves both and knows every risk; or one team working alone.

    🗣️ Plain: one controller with a radio to both crews and a perfect map: the yardstick for everything learnt.
    💻 Developer: backward induction over the clock on arrays (C + 1, C + 1, 4); teams=1 puts team 2 out from the
    start. Returns value (from the start) and plan (T, C + 1, C + 1, 4), the joint move 4·a1 + a2 after t moves (ties:
    lowest). O(T·16·4·C²).
    🔬 Technical: the finite-horizon optimum of the multi-agent MDP, an upper bound on every decentralised pair of plans.

    Hand-derived: the strip above: 1.92 with two teams; alone, 2 − 3 × 0.04 = 1.88.
    """
    C, T = model["C"], model["clock"]
    n = C + 1
    V, plan = np.zeros((n, n, 4)), np.zeros((T, n, n, 4), np.int8)
    left = np.arange(4)
    bits = np.array([0, 1, 1, 2])
    for t in reversed(range(T)):
        Q = np.full((16, n, n, 4), 0.0)
        for a in range(16):
            a1, a2 = divmod(a, 4)
            for h1 in (0, 1):
                for h2 in (0, 1):
                    c1 = model["risk"][:, a1] if h1 else 1 - model["risk"][:, a1]
                    c2 = model["risk"][:, a2] if h2 else 1 - model["risk"][:, a2]
                    n1 = np.full(n, C) if h1 else model["to"][:, a1]
                    n2 = np.full(n, C) if h2 else model["to"][:, a2]
                    got = left[None, None] & (model["collect"][n1][:, None, None] | model["collect"][n2][None, :, None])
                    rest = left[None, None] & ~got
                    pts = model["cost"][:, a1][:, None, None] + model["cost"][:, a2][None, :, None] + mdp.HIT * (h1 + h2) + model["pay"] * bits[got]
                    ahead = V[n1[:, None, None], n2[None, :, None], rest]
                    Q[a] += (c1[:, None] * c2[None, :])[..., None] * (pts + ahead)
        Q[:, :, :, 0] = 0
        Q[:, C, C, :] = 0
        plan[t] = mdp.best_actions(np.moveaxis(Q, 0, -1)).argmax(-1)
        V = Q.max(0)
    p1, p2, m = model["start"]
    return {"value": float(V[p1, C if teams == 1 else p2, m]), "plan": plan}


def team_learn(model: dict, how: str, episodes: int, alpha: float, epsilon: float, seed: int = 0, roles=None,
               checkpoints=()) -> dict:
    """Two teams learn from shared runs, in one of three ways: each for itself, each with its own table but one shared
    correction, or one planner choosing both moves.

    🗣️ Plain: 'own' — each crew scores its own moves by the points the pair earned, as if the other crew were weather.
    'sum' — each crew keeps its own scores, but the two are corrected together so that their total matches what the
    pair earned. 'joint' — one controller keeps a score for every pair of moves in every pair of places.
    💻 Developer: how = 'own' (independent Q-learning), 'sum' (value decomposition) or 'joint' (one table). A crew's own
    table is indexed (place, left), (C + 1)·4 rows of 4; the joint one (place 1, place 2, left), rows of 16. roles =
    (b1, b2), with 'own' only: crew i is paid for its own steps, hits and casualty b_i alone. Returns tables (a pair of
    arrays, or a dict of rows met), `plans` at each of `checkpoints` (greedy moves) and rows, the table rows met.
    O(steps).
    🔬 Technical: 'own': Q_i(o_i, a_i) += α[r + max Q_i(o_i', ·) − Q_i(o_i, a_i)], r shared, non-stationary because the
    partner learns too. 'sum': VDN (Sunehag et al. 2018), Q_1 + Q_2 fitted to r + Σ_i max Q_i(o_i', ·), each table moved by
    α times the common error. 'joint': Q-learning on the multi-agent MDP. ε is per crew.

    Hand-derived: the strip above with a 1-move clock, one run, α = 1, ε = 0, all scores 0: both crews go up first (ties), pay −0.08; 'own'
    sets each Q_i(middle, up) to −0.08, 'sum' also −0.08 each, so their total is −0.16: α there acts twice. 'joint' sets
    the pair (up, up) to −0.08.
    """
    if how not in ("own", "sum", "joint"):
        raise ValueError("how is 'own', 'sum' or 'joint'")
    rnd, C = random.Random(seed), model["C"]
    to, risk, cost, collect = (model[k].tolist() for k in ("to", "risk", "cost", "collect"))
    q = [[[0.0] * 4 for _ in range((C + 1) * 4)] for _ in range(2)]
    J, plans, marks, pay = {}, [], set(int(c) for c in checkpoints), model["pay"]
    met = [set(), set()]
    for k in range(episodes):
        p, left, done, t = [model["start"][0], model["start"][1]], model["start"][2], False, 0
        while not done:
            o = [p[i] * 4 + left for i in (0, 1)]
            met[0].add(o[0]); met[1].add(o[1])
            if how == "joint":
                row = J.setdefault((p[0], p[1], left), [0.0] * 16)
                best = divmod(_best(row), 4)
            else:
                best = [_best(q[i][o[i]]) for i in (0, 1)]
            a = [rnd.randrange(4) if rnd.random() < epsilon else best[i] for i in (0, 1)]
            r = [cost[p[i]][a[i]] for i in (0, 1)]
            nxt = [C, C]
            for i in (0, 1):
                if risk[p[i]][a[i]] and rnd.random() < risk[p[i]][a[i]]:
                    r[i] += mdp.HIT
                else:
                    nxt[i] = to[p[i]][a[i]]
            got = left & (collect[nxt[0]] | collect[nxt[1]])
            rest, t = left & ~got, t + 1
            done = rest == 0 or nxt[0] == nxt[1] == C or t >= model["clock"]
            total, o2 = r[0] + r[1] + pay * (got & 1) + pay * (got >> 1), [nxt[i] * 4 + rest for i in (0, 1)]
            if how == "own":
                for i in (0, 1):
                    x = total if roles is None else r[i] + pay * bool(got & (1 << roles[i]))
                    old = q[i][o[i]][a[i]]
                    q[i][o[i]][a[i]] = old + alpha * (x + (0.0 if done else max(q[i][o2[i]])) - old)
            elif how == "sum":
                err = total + (0.0 if done else max(q[0][o2[0]]) + max(q[1][o2[1]])) - q[0][o[0]][a[0]] - q[1][o[1]][a[1]]
                for i in (0, 1):
                    q[i][o[i]][a[i]] += alpha * err
            else:
                ahead = 0.0 if done else max(J.setdefault((nxt[0], nxt[1], rest), [0.0] * 16))
                j = 4 * a[0] + a[1]
                row[j] += alpha * (total + ahead - row[j])
            p, left = nxt, rest
        if k + 1 in marks:
            plans.append({s: divmod(_best(v), 4) for s, v in J.items()} if how == "joint" else
                         tuple(mdp.greedy(np.array(x)) for x in q))
    return {"tables": J if how == "joint" else tuple(np.array(x) for x in q), "plans": plans,
            "rows": len(J) if how == "joint" else len(met[0]) + len(met[1])}


def team_value(model: dict, plan) -> dict:
    """What a pair of plans is really worth, worked out from the rules rather than by playing.

    🗣️ Plain: follow both crews' plans on paper through every way the fire could fall, and average.
    💻 Developer: plan: a pair of arrays ((C + 1)·4,), one per crew, or a dict (p1, p2, left) → (a1, a2), missing
    states moving up. Spreads the chance over the states reached, up to the clock. Returns value, reached (mean number of
    casualties reached), both (chance of reaching both), time (mean moves until the run ends). O(T × states in play).
    🔬 Technical: exact finite-horizon policy evaluation from the start state.

    Hand-derived: the strip above: crew 1 always left, crew 2 always right: value 1.92, both reached with chance 1 in
    1 move. Both always right with a clock of 24: 0.92 − 23 × 0.08 = −0.92, one reached.
    """
    now, out = {model["start"]: 1.0}, {"value": 0.0, "reached": 0.0, "both": 0.0, "time": 0.0}
    for _ in range(model["clock"]):
        nxt = {}
        for s, c in now.items():
            a = plan.get(s, (0, 0)) if isinstance(plan, dict) else (int(plan[0][s[0] * 4 + s[2]]), int(plan[1][s[1] * 4 + s[2]]))
            out["time"] += c
            for chance, pts, s2, ended in team_step(model, s, a):
                out["value"] += c * chance * pts
                out["reached"] += c * chance * bin(s[2] & ~s2[2]).count("1")
                out["both"] += c * chance * (s2[2] == 0)
                if not ended:
                    nxt[s2] = nxt.get(s2, 0.0) + c * chance
        now = nxt
    return out
