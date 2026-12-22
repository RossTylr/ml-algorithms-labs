"""shared.methods.td — learning what squares are worth, and which move to make, from runs of the evacuation simulator
alone, without its rules (module 21, Tabular, 21.02.02): a rule that slips (ε-soft) and its exact values, the model a
slipping crew faces, plans scored exactly under a clock, runs played in shared.rl.EvacGrid itself, and five learners —
Monte Carlo, TD(0) and TD(λ) for the values of a fixed rule; SARSA and Q-learning for a plan — with the error of a set
of values against the answer.

Conventions. On the evacuation grid a learner's state is s = cell + C·stabilised (C = n² cells; shared.rl.EvacGrid's
`state()` and its `stabilised` flag), numbered as shared.methods.mdp numbers them, or the cell alone with flag=False.
Moves are 0–3: up, down, left, right. An episode is a dict: "states" (T + 1 ints, the last where the run stopped),
"actions" (T), "rewards" (T), "end" ("hit", "arrived" or "clock"). A run stops when EvacGrid says done — a hit,
arrival or the clock — and no learner looks past that step (the value after it is 0), whatever stopped it. Ties: the
first of up, down, left, right within 1e-9 of the best, as mdp.greedy. ε-greedy: with chance ε a move drawn uniformly
from all four (the best included), else the best. Draws: the moves from Python's random.Random(seed), the hits from
EvacGrid's own numpy RandomState(seed). The value learners take an array of step sizes and run them all on the same
episodes, so a comparison across step sizes, or between learners, is paired.
"""
from __future__ import annotations

import random

import numpy as np

from . import mdp

__all__ = ["soft_rule", "slip_model", "rule_values", "plan_values", "play", "mc", "td0", "td_lambda", "sarsa",
           "q_learning", "value_error"]

TOL = 1e-9


def _best(q) -> int:
    """The first move within TOL of the largest action value (mdp.greedy's rule), for one state's list of four."""
    m = max(q)
    for i, x in enumerate(q):
        if x >= m - TOL:
            return i
    return 0


def soft_rule(plan, epsilon: float, n_actions: int = 4) -> np.ndarray:
    """A plan that slips: in every state, the plan's move with chance 1 − ε + ε/A, each move with chance ε/A.

    🗣️ Plain: a crew follows the plan, but now and then — a fraction ε of moves — goes a way picked at random (which
    may by luck be the plan's own way). This writes down, square by square, the chance of each move.
    💻 Developer: plan (S,) ints → probabilities (S, A), rows summing to 1. O(S·A).
    🔬 Technical: the ε-soft policy around π: μ(a | s) = ε/A + (1 − ε)·1[a = π(s)]; ε = 0 is π itself, ε = 1 uniform.

    Hand-derived: plan [1, 3], ε = 0.2: rows [0.05, 0.85, 0.05, 0.05] and [0.05, 0.05, 0.05, 0.85].
    """
    plan = np.asarray(plan, int)
    out = np.full((len(plan), n_actions), epsilon / n_actions)
    out[np.arange(len(plan)), plan] += 1 - epsilon
    return out


def slip_model(P, R, epsilon: float) -> tuple:
    """The model a crew faces when each move it chooses is replaced, with chance ε, by a move drawn at random.

    🗣️ Plain: if one move in ten goes a random way, choosing "down" really means "down nine times in ten, any way
    otherwise". This rewrites the table of moves so that each choice carries that slip; the best plan for this table
    is the best plan for a crew that slips.
    💻 Developer: P (S, A, S), R (S, A) → P_ε = (1 − ε)·P + ε·mean_b P[:, b], R_ε likewise. O(S²·A).
    🔬 Technical: choosing a in the slip model is acting with the ε-soft policy whose greedy move is a, so
    V*_ε = max over ε-soft policies (Sutton and Barto 2018, §5.4): the fixed point an on-policy learner with fixed ε
    (SARSA) aims at, where an off-policy learner (Q-learning) aims at V* of P itself.

    Hand-derived: a 1 × 2 strip, start then Role 2: right pays 0.96 and ends; up, down and left bump, pay −0.04, stay.
    ε = 0.4: R_ε(right) = 0.6 × 0.96 + 0.1 × (0.96 − 0.12) = 0.66, and the casualty stays with chance 0.3; value
    iteration on it gives 0.66 / 0.7 = 0.942857.
    """
    P, R = np.asarray(P, float), np.asarray(R, float)
    return ((1 - epsilon) * P + epsilon * P.mean(1, keepdims=True),
            (1 - epsilon) * R + epsilon * R.mean(1, keepdims=True))


def rule_values(P, R, rule, start: int, gamma: float = 1.0, horizon: int | None = None) -> dict:
    """What a rule that may choose at random is worth from every state, and how often a run from the start visits each.

    🗣️ Plain: the answer key for learning. Given the true table of moves (which the learners never see), work out
    exactly what a crew following the rule scores on average from each square, and how many times a run from the
    point of injury passes through each square on average.
    💻 Developer: rule (S, A) probabilities. horizon None: solve (I − γP_μ)V = R_μ and (I − γP_μᵀ)n = e_start, O(S³);
    raises ValueError if the rule never ends from some state with γ = 1. horizon T: T backups, V_T = Σ_{t<T} γᵗP_μᵗ R_μ
    and n = Σ_{t<T} γᵗ e_start P_μᵗ. Visits are discounted by γᵗ when γ < 1. Returns {"V": (S,), "visits": (S,)}.
    🔬 Technical: P_μ(s, s') = Σ_a μ(a|s) P(s, a, s'), R_μ(s) = Σ_a μ(a|s) R(s, a); V^μ = (I − γP_μ)⁻¹R_μ exists when
    γ < 1 or P_μ's spectral radius is below 1 (the rule ends from every state). n(s) = E[visits to s in a run from
    the start], so n / Σn is the on-policy distribution that weights the value error (Sutton and Barto 2018, §9.2).

    Hand-derived: the 1 × 2 strip with right taken w.p. 0.7 and a bump 0.3 (soft_rule([right], 0.4)):
    V = 0.7 × 0.96 + 0.3 × (−0.04 + V) → V = 0.66 / 0.7 = 0.942857, visits to the start 1 / 0.7 = 1.428571; with a
    2-step clock V = 0.66 + 0.3 × 0.66 = 0.858 and visits 1 + 0.3 = 1.3.
    """
    P, R, rule = np.asarray(P, float), np.asarray(R, float), np.asarray(rule, float)
    S = len(R)
    Pm, Rm = np.einsum("sa,sat->st", rule, P), (rule * R).sum(1)
    e = np.zeros(S)
    e[start] = 1.0
    if horizon is None:
        alive = np.ones(S)
        for _ in range(S):
            alive = Pm @ alive
        if gamma >= 1 and alive.max() > 1 - 1e-12:
            raise ValueError("the rule never ends from some state, so with gamma = 1 its value has no finite solution")
        return {"V": np.linalg.solve(np.eye(S) - gamma * Pm, Rm), "visits": np.linalg.solve(np.eye(S) - gamma * Pm.T, e)}
    V, visits, x = np.zeros(S), np.zeros(S), e
    for _ in range(horizon):
        V = Rm + gamma * Pm @ V
        visits, x = visits + x, gamma * (x @ Pm)
    return {"V": V, "visits": visits}


def plan_values(model: dict, plans, horizon: int) -> dict:
    """Many fixed plans scored at once, exactly, when a clock stops the run after `horizon` moves.

    🗣️ Plain: a learner ends with a plan, a move for every square. This works out exactly what each plan scores from
    every square, and its chance of reaching Role 2, when the clock stops the run — for thousands of plans together.
    💻 Developer: model from mdp.evac_model; plans (n, S) ints (or (S,)). Uses that each move leads to one state if the
    run goes on: V ← R[s, π(s)] + p_on[s, π(s)]·V[next(s, π(s))], `horizon` times, vectorised over plans; O(n·S·T)
    time and O(n·S) memory, where policy_evaluation would hold an (S, S) matrix per plan. Returns {"V": (n, S),
    "arrive": (n, S)}, or (S,) arrays for one plan. Raises ValueError if some move can lead to two states.
    🔬 Technical: finite-horizon policy evaluation V_T^π = Σ_{t<T} P_πᵗ R_π, here with P_π having at most one nonzero
    entry per row (moves land where aimed; only a hit, which ends the run, is random); equals
    mdp.policy_evaluation(P, R, π, horizon=T) and, with R replaced by the arrival chance, the chance of arriving.

    Hand-derived: the 2 × 3 grid of mdp's tests (threat (0, 1), slow (1, 1), Role 2 (1, 2)): right, right, down from
    the start is worth −0.14 + 0.9 × (−0.04) + 0.9 × 0.96 = 0.688 with arrival 0.9; down, right, right 0.80 with
    arrival 1; with a 2-move clock −0.176 and −0.16, arrival 0.
    """
    plans = np.asarray(plans, int)
    one = plans.ndim == 1
    plans = np.atleast_2d(plans)
    P, R, nxt = model["P"], model["R"], model["next"]
    if ((P > 0).sum(2) > 1).any():
        raise ValueError("a move leads to more than one state; use mdp.policy_evaluation")
    on = P.sum(2)                                                  # chance the run goes on after (s, a)
    n, S = plans.shape
    idx = np.arange(S)
    r, p, go, arr = R[idx, plans], on[idx, plans], np.maximum(nxt[idx, plans], 0), model["arrive"][idx, plans]
    rows = np.arange(n)[:, None]
    V, A = np.zeros((n, S)), np.zeros((n, S))
    for _ in range(horizon):
        V, A = r + p * V[rows, go], arr + p * A[rows, go]
    return {"V": V[0], "arrive": A[0]} if one else {"V": V, "arrive": A}


def _state(env, C: int, flag: bool) -> int:
    return env.state() + (C * env.stabilised if flag else 0)


def play(spec: dict, rule, episodes: int, seed: int = 0, flag: bool = True) -> list:
    """Runs of shared.rl.EvacGrid itself under a fixed rule (or a fixed script of moves): the data the value learners
    learn from.

    🗣️ Plain: send the crew out again and again, following the rule, and write down every square they pass, every move
    and what each move paid, until the run stops.
    💻 Developer: rule (S, A) probabilities indexed by the learner's state (flag: cell + C·stabilised, else the cell),
    or a list of move lists, one per episode (a script; then `episodes` is ignored). One EvacGrid(spec, seed), reset
    before each run; moves drawn with random.Random(seed). Returns a list of episodes (see the module docstring).
    O(total steps) Python steps, about a microsecond each.
    🔬 Technical: on-policy samples of the Markov chain the rule induces on (cell, flag), each run stopped at its first
    hit, arrival or the clock; the returns of a run are unbiased for V^μ(start) under the simulator's own rules.

    Hand-derived: load_evac() with threat_risk 0, scripted down ×5 then right ×5: 10 moves paying −0.04 × 7 −
    0.12 × 3 + 1 = 0.36 in total, end "arrived", states 0, 6, …, 30, 31, …, 35 (Role 1 never entered).
    """
    from shared.rl import EvacGrid

    env, rnd = EvacGrid(spec, seed=seed), random.Random(seed)
    C = env.n * env.n
    script = None if hasattr(rule, "shape") else list(rule)
    cum = None if script is not None else np.cumsum(np.asarray(rule, float), 1).tolist()
    out = []
    for k in range(len(script) if script is not None else episodes):
        env.reset()
        states, actions, rewards, done, info, t = [_state(env, C, flag)], [], [], False, {}, 0
        while not done:
            if script is not None:
                if t >= len(script[k]):
                    break
                a = script[k][t]
            else:
                u, c = rnd.random(), cum[states[-1]]
                a = next((i for i, x in enumerate(c) if u < x), len(c) - 1)
            _, r, done, info = env.step(a)
            states.append(_state(env, C, flag))
            actions.append(a)
            rewards.append(r)
            t += 1
        end = "hit" if info.get("hit") else "arrived" if env.pos == tuple(spec["goal"]) else "clock" if done else "script"
        out.append({"states": states, "actions": actions, "rewards": rewards, "end": end})
    return out


def _start(n_states: int, alphas, v0) -> tuple:
    alphas = np.atleast_1d(np.asarray(alphas, float))
    V = np.empty((len(alphas), n_states))
    V[:] = v0
    return alphas, V


def mc(episodes: list, n_states: int, alphas, v0=0.0, gamma: float = 1.0, log: bool = False):
    """Every-visit Monte Carlo with a constant step size: wait for the run to end, then move each square's value towards
    the total the run actually paid from that square on.

    🗣️ Plain: after each run, for every square the casualty passed, add up everything the run paid from that moment to
    the end (the return), and move the square's value a fraction α of the way towards it. Nothing is learned until the
    run is over, and nothing is guessed: only what happened counts.
    💻 Developer: for each episode, G = 0; for t = T−1 … 0: G = r_t + γG; dV[s_t] += α(G − V[s_t]); then V += dV. Every
    increment uses the values the episode began with. alphas (k,) run side by side; v0 a number or (S,). Returns the
    values after each episode, (N + 1, k, S) (row 0 the start); with log=True also the per-step returns of the first
    step size. O(steps·k) time.
    🔬 Technical: V(s) ← V(s) + α Σ_{t: S_t = s} (G_t − V(s)), G_t = Σ_{j≥t} γ^{j−t} R_{j+1}: each G_t from a visit
    to s has mean V^μ(s), so step sizes with Σα = ∞, Σα² < ∞ (sufficient, not necessary) take V to V^μ (every-visit
    MC; Singh and Sutton 1996); a constant α leaves it fluctuating around V^μ, the more the larger α. Equals offline
    TD(λ = 1) with accumulating traces.

    Hand-derived: one episode P → T → P → T → (0, 2) → (1, 2) → Role 2 on a 3 × 3 toy, rewards −0.04 ×5 then 0.96,
    α = 0.5, values 0: returns 0.76, 0.80, 0.84, 0.88, 0.92, 0.96; P (visited at steps 1 and 3) gets
    0.5 × 0.76 + 0.5 × 0.84 = 0.80, T 0.5 × (0.80 + 0.88) = 0.84, (0, 2) 0.46, (1, 2) 0.48.
    """
    alphas, V = _start(n_states, alphas, v0)
    hist = np.empty((len(episodes) + 1,) + V.shape)
    hist[0], rec = V, []
    for k, ep in enumerate(episodes):
        S_, Rw, G, dV = ep["states"], ep["rewards"], 0.0, np.zeros_like(V)
        for t in range(len(Rw) - 1, -1, -1):
            G = Rw[t] + gamma * G
            s = S_[t]
            dV[:, s] += alphas * (G - V[:, s])
            if log:
                rec.append({"episode": k, "step": t + 1, "s": s, "G": G, "old": float(V[0, s])})
        V += dV
        hist[k + 1] = V
    return (hist, sorted(rec, key=lambda d: (d["episode"], d["step"]))) if log else hist


def td0(episodes: list, n_states: int, alphas, v0=0.0, gamma: float = 1.0, log: bool = False):
    """TD(0): after every single move, nudge the square just left towards what the move paid plus the current guess of
    the square reached.

    🗣️ Plain: rather than wait for the run to end, after each move compare two guesses: what you thought the last
    square was worth, and what the move paid plus what you think the new square is worth. Move the old guess a fraction
    α of the way towards the new one. A guess is updated from another guess; this is bootstrapping.
    💻 Developer: for each step: target = r_t + γV[s_{t+1}] (just r_t on the run's last step); V[s_t] += α(target −
    V[s_t]), at once, so a later step of the same run sees it. alphas (k,) side by side. Returns (N + 1, k, S); with
    log=True also the per-step targets of the first step size. O(steps·k) time, O(k·S) memory.
    🔬 Technical: V(S_t) ← V(S_t) + α[R_{t+1} + γV(S_{t+1}) − V(S_t)] (Sutton 1988). The target is biased (it uses
    V) but has lower variance than G_t. Sufficient for V → V^μ with probability 1: a fixed rule on a Markov state,
    every state visited infinitely often, step sizes with Σα = ∞, Σα² < ∞. A constant α leaves V fluctuating; on a
    state that is not Markov the fixed point is a different one.

    Hand-derived: the 3 × 3 toy episode, α = 0.5, values 0: step 1 V(P) = 0.5 × (−0.04 + 0) = −0.02; step 2 V(T) =
    0.5 × (−0.04 − 0.02) = −0.03; step 3 V(P) = −0.02 + 0.5 × (−0.04 − 0.03 + 0.02) = −0.045; step 4 V(T) = −0.035;
    step 5 V(0, 2) = −0.02; step 6 V(1, 2) = 0.5 × 0.96 = 0.48.
    """
    alphas, V = _start(n_states, alphas, v0)
    hist = np.empty((len(episodes) + 1,) + V.shape)
    hist[0], rec = V, []
    for k, ep in enumerate(episodes):
        S_, Rw = ep["states"], ep["rewards"]
        last = len(Rw) - 1
        for t in range(last + 1):
            s = S_[t]
            target = Rw[t] + (gamma * V[:, S_[t + 1]] if t < last else 0.0)
            if log:
                rec.append({"episode": k, "step": t + 1, "s": s, "r": Rw[t], "s2": S_[t + 1],
                            "target": float(np.atleast_1d(target)[0]), "old": float(V[0, s])})
            V[:, s] += alphas * (target - V[:, s])
            if log:
                rec[-1]["new"] = float(V[0, s])
        hist[k + 1] = V
    return (hist, rec) if log else hist


def td_lambda(episodes: list, n_states: int, alphas, lam: float, v0=0.0, gamma: float = 1.0, online: bool = True,
              trace: str = "accumulating") -> np.ndarray:
    """TD(λ) with eligibility traces: each move's surprise is passed back to every square visited earlier in the run,
    fading by λ a step.

    🗣️ Plain: TD(0) corrects only the square just left. TD(λ) keeps a fading memory of the squares behind it (the
    trace): each surprise corrects all of them, the most recent most. λ sets how fast the memory fades: at 0 only the
    last square (TD(0)); at 1 nothing fades, and the corrections add up to waiting for the run's end (Monte Carlo).
    💻 Developer: per episode, e = 0; each step: δ = r_t + γV[s_{t+1}] − V[s_t] (r_t − V[s_t] on the last step);
    e *= γλ; e[s_t] += 1 (accumulating) or e[s_t] = 1 (replacing); V += α·δ·e at once (online) or summed and added at
    the episode's end (online=False). alphas (k,) side by side (the trace does not depend on α). Returns
    (N + 1, k, S). O(steps·k·S) time, O(k·S) memory.
    🔬 Technical: backward view of TD(λ) (Sutton 1988). λ = 0 is TD(0) step for step. Offline, accumulating traces sum
    to the λ-return increments α Σ_t (G_t^λ − V(S_t)), so at λ = 1 they are every-visit MC exactly (replacing traces:
    first-visit MC; Singh and Sutton 1996). Online, λ = 1 differs from MC by terms of order α². Accumulating traces
    can exceed 1 on revisits, so online updates with large α·λ can overshoot.

    Hand-derived: the 3 × 3 toy episode, α = 0.5: λ = 0 gives TD(0)'s −0.045, −0.035, −0.02, 0.48; offline λ = 1 gives
    Monte Carlo's 0.80, 0.84, 0.46, 0.48; offline λ = 0.5 at P: δ = −0.04 ×5 then 0.96 (values 0), traces at P 1,
    0.5, 1.25, 0.625, 0.3125, 0.15625 → 0.5 × Σ δ·e = 0.5 × (−0.04 × 3.6875 + 0.96 × 0.15625) = 0.0012500.
    """
    if trace not in ("accumulating", "replacing"):
        raise ValueError("trace is 'accumulating' or 'replacing'")
    alphas, V = _start(n_states, alphas, v0)
    hist = np.empty((len(episodes) + 1,) + V.shape)
    hist[0] = V
    decay = gamma * lam
    for k, ep in enumerate(episodes):
        S_, Rw = ep["states"], ep["rewards"]
        last, e = len(Rw) - 1, np.zeros(n_states)
        dV = None if online else np.zeros_like(V)
        for t in range(last + 1):
            s = S_[t]
            delta = Rw[t] + (gamma * V[:, S_[t + 1]] if t < last else 0.0) - V[:, s]
            e *= decay
            if trace == "accumulating":
                e[s] += 1.0
            else:
                e[s] = 1.0
            if online:
                V += np.outer(alphas * delta, e)
            else:
                dV += np.outer(alphas * delta, e)
        if not online:
            V += dV
        hist[k + 1] = V
    return hist


def _control(kind: str, spec: dict, episodes: int, alpha: float, epsilon: float, seed: int, flag: bool, q0: float,
             script, checkpoints, log: bool) -> dict:
    from shared.rl import EvacGrid

    env, rnd = EvacGrid(spec, seed=seed), random.Random(seed)
    C = env.n * env.n
    S = 2 * C if flag else C
    Q = [[float(q0)] * 4 for _ in range(S)]
    n = len(script) if script is not None else episodes
    marks = set(int(c) for c in checkpoints)
    returns, lengths, hit, arrived, plans, rec = np.zeros(n), np.zeros(n, int), np.zeros(n, bool), np.zeros(n, bool), [], []

    def choose(s, k, t):
        if script is not None:
            return script[k][t] if t < len(script[k]) else None
        if rnd.random() < epsilon:
            return rnd.randrange(4)
        return _best(Q[s])

    for k in range(n):
        env.reset()
        s, G, t, info, done = _state(env, C, flag), 0.0, 0, {}, False
        a = choose(s, k, 0)
        while a is not None:
            _, r, done, info = env.step(a)
            s2, t = _state(env, C, flag), t + 1
            G += r
            if done:                                        # a hit, arrival or the clock: no look-ahead
                nxt, target = None, r
            elif kind == "sarsa":                           # the next move is chosen before the update
                nxt = choose(s2, k, t)
                if nxt is None:
                    raise ValueError("a script for SARSA must run until EvacGrid stops the run")
                target = r + Q[s2][nxt]
            else:                                           # Q-learning: the best-looking move, chosen or not
                nxt, target = None, r + max(Q[s2])
            old = Q[s][a]
            Q[s][a] = old + alpha * (target - old)
            if log:
                rec.append({"episode": k, "step": t, "s": s, "a": a, "r": r, "s2": s2, "next": nxt, "target": target,
                            "old": old, "new": Q[s][a]})
            if done:
                break
            s, a = s2, (nxt if kind == "sarsa" else choose(s2, k, t))
        returns[k], lengths[k], hit[k] = G, t, bool(info.get("hit"))
        arrived[k] = env.pos == tuple(spec["goal"]) and not hit[k]
        if k + 1 in marks:
            plans.append(mdp.greedy(np.array(Q)))
    out = {"Q": np.array(Q), "returns": returns, "lengths": lengths, "hit": hit, "arrived": arrived,
           "plans": np.array(plans, int).reshape(len(plans), S)}
    if log:
        out["log"] = rec
    return out


def sarsa(spec: dict, episodes: int, alpha: float, epsilon: float, seed: int = 0, flag: bool = True, q0: float = 0.0,
          script=None, checkpoints=(), log: bool = False) -> dict:
    """SARSA: learn a plan while following it, with ε-greedy exploration, valuing each move by the move actually made
    next (on-policy).

    🗣️ Plain: the crew keeps a score for every move from every square. After each move it looks at what the move paid
    and at the score of the move it is about to make next — even when that next move is a random one — and nudges the
    old score towards their sum. So it learns what its own way of moving, slips included, is worth.
    💻 Developer: Q = q0; each episode: s = reset, a = ε-greedy(Q[s]); loop: r, s' = step(a); a' = ε-greedy(Q[s']);
    Q[s][a] += α(r + Q[s'][a'] − Q[s][a]) (just r when the run stops); s, a = s', a'. Plays shared.rl.EvacGrid itself.
    script: lists of moves to follow instead (the by-hand). Returns Q (S, 4); per episode its return, length, and
    whether it was hit or arrived; plans (greedy, mdp.greedy's tie rule) after the episode counts in `checkpoints`
    (k, S); with log=True every update.
    O(steps) Python steps.
    🔬 Technical: Q(S, A) ← Q(S, A) + α[R + γQ(S', A') − Q(S, A)], γ = 1 here (Rummery and Niranjan 1994). With a
    fixed ε its target is the Q of the ε-greedy policy it follows, so where it settles it settles on the best ε-soft
    policy (the slip_model's optimum), not on Q*; only with ε shrinking to 0 (and every pair still tried infinitely
    often, Σα = ∞, Σα² < ∞) is its limit Q*.

    Hand-derived: the 3 × 3 toy episode, α = 0.5, Q 0: step 1 Q(P, right) = 0.5 × (−0.04 + Q(T, left) = 0) = −0.02;
    step 2 Q(T, left) = 0.5 × (−0.04 + Q(P, right) = −0.02) = −0.03 — the next move made, already found to cost;
    step 3 Q(P, right) = −0.02 + 0.5 × (−0.04 + 0 + 0.02) = −0.03; step 6 Q((1, 2), down) = 0.48.
    """
    return _control("sarsa", spec, episodes, alpha, epsilon, seed, flag, q0, script, checkpoints, log)


def q_learning(spec: dict, episodes: int, alpha: float, epsilon: float, seed: int = 0, flag: bool = True,
               q0: float = 0.0, script=None, checkpoints=(), log: bool = False) -> dict:
    """Q-learning: learn the best plan while moving ε-greedily, valuing each move by the best-looking move from the square
    reached, whatever is actually done next (off-policy).

    🗣️ Plain: the same scores as SARSA, but after each move the crew adds what it paid to the score of the best move
    from the new square, as if it would always move well from there on. It learns about the careful plan while
    still, now and then, moving at random.
    💻 Developer: Q = q0; each episode: s = reset; loop: a = ε-greedy(Q[s]); r, s' = step(a); Q[s][a] += α(r +
    max Q[s'] − Q[s][a]) (just r when the run stops); s = s'. Same arguments and returns as sarsa. O(steps).
    🔬 Technical: Q(S, A) ← Q(S, A) + α[R + γ max_a Q(S', a) − Q(S, A)] (Watkins and Dayan 1992). Sufficient for
    Q → Q* with probability 1, whatever the exploring rule: bounded rewards, every pair updated infinitely often,
    step sizes with Σα = ∞, Σα² < ∞, and γ < 1 (with γ = 1, every rule must end its runs). A constant α leaves Q
    fluctuating; the max over noisy estimates is biased upward.

    Hand-derived: the 3 × 3 toy episode, α = 0.5, Q 0: step 1 Q(P, right) = −0.02; step 2 Q(T, left) =
    0.5 × (−0.04 + max Q(P, ·) = 0) = −0.02 — the best-looking move, one not yet tried; step 3 Q(P, right) = −0.03.
    """
    return _control("q", spec, episodes, alpha, epsilon, seed, flag, q0, script, checkpoints, log)


def value_error(values, truth, weights) -> np.ndarray:
    """How far a set of values is from the answer: the root of the visit-weighted mean squared difference.

    🗣️ Plain: square by square, take the learned value minus the true value, square it, and average, giving each square
    weight by how often a run passes through it; then take the square root, to be back in points.
    💻 Developer: values (..., S), truth (S,), weights (S,) ≥ 0 → sqrt(Σ w (v − t)² / Σ w), over the last axis.
    O(size of values).
    🔬 Technical: √VE with VE(V) = Σ_s μ(s)(V(s) − V^π(s))², μ the on-policy distribution (Sutton and Barto 2018,
    §9.2); states a run never visits carry no weight.

    Hand-derived: values [1, 2], truth [0, 0], weights [1, 3]: √((1 + 12) / 4) = √3.25 = 1.8027756.
    """
    v, t, w = np.asarray(values, float), np.asarray(truth, float), np.asarray(weights, float)
    return np.sqrt(((v - t) ** 2 * w).sum(-1) / w.sum())
